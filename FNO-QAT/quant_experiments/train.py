"""Training entry-point for FNO quantization experiments."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import Adam
from tqdm import tqdm

from .data import NormalizationStats, create_dataloaders
from .evaluate import evaluate_model
from .models import FNO2d
from .quant import (
    AdaRoundQuantStrategy,
    APoTQuantStrategy,
    LSQQuantStrategy,
    PACTQuantStrategy,
    QDropQuantStrategy,
)
from .utils import (
    RunningAverage,
    configure_logging,
    count_parameters,
    ensure_dir,
    load_config,
    move_batch_to_device,
    save_json,
    set_random_seeds,
)

STRATEGY_FACTORY = {
    "lsq": LSQQuantStrategy,
    "pact": PACTQuantStrategy,
    "apot": APoTQuantStrategy,
    "qdrop": QDropQuantStrategy,
    "adaround": AdaRoundQuantStrategy,
}


def build_model(config: Dict[str, Any], sample_batch: Dict[str, torch.Tensor]) -> FNO2d:
    model_cfg = config["model"].copy()
    use_grid = model_cfg.get("use_grid", True)
    base_channels = sample_batch["x"].shape[1]
    configured_channels = model_cfg.get("in_channels", base_channels)
    if configured_channels != base_channels:
        model_cfg["in_channels"] = base_channels
    return FNO2d(**model_cfg)


def load_base_checkpoint(model: nn.Module, checkpoint_path: Optional[str], device: torch.device) -> Optional[NormalizationStats]:
    if not checkpoint_path:
        return None
    path = Path(checkpoint_path)
    if not path.exists():
        return None
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model_state"])
    norm_state = state.get("norm_state")
    if norm_state:
        return NormalizationStats(
            dataset_mean=torch.tensor(norm_state["dataset_mean"]),
            dataset_std=torch.tensor(norm_state["dataset_std"]),
            source_mean=torch.tensor(norm_state["source_mean"]),
            source_std=torch.tensor(norm_state["source_std"]),
            perm_min=torch.tensor(norm_state["perm_min"]),
            perm_max=torch.tensor(norm_state["perm_max"]),
        )
    return None


def instantiate_strategy(config: Dict[str, Any]):
    method = config.get("quantization", {}).get("method", "none")
    if method in ("none", "fp32", None):
        return None
    strategy_cls = STRATEGY_FACTORY.get(method.lower())
    if strategy_cls is None:
        raise ValueError(f"Unknown quantization method: {method}")
    return strategy_cls(config["quantization"])


def train_epoch(
    model: nn.Module,
    dataloader,
    optimizer,
    device: torch.device,
    strategy=None,
    grad_clip: float = 0.0,
) -> Dict[str, float]:
    criterion = nn.MSELoss()
    model.train()
    loss_meter = RunningAverage()
    progress = tqdm(dataloader, desc="train", leave=False)
    for batch in progress:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad()
        outputs = model(batch["x"], grid=batch.get("grid"))
        loss = criterion(outputs, batch["y"])
        loss.backward()
        if grad_clip and grad_clip > 0:
            clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if strategy is not None and hasattr(strategy, "step"):
            strategy.step()
        loss_meter.update(loss.item(), batch["y"].size(0))
        progress.set_postfix(loss=loss_meter.value)
    return {"loss": loss_meter.value}


def save_checkpoint(
    model: nn.Module,
    optimizer,
    config: Dict[str, Any],
    norm_state: NormalizationStats,
    output_path: Path,
    run_name: str,
) -> None:
    state = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": config,
        "run_name": run_name,
        "norm_state": norm_state.to_dict(),
    }
    torch.save(state, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FNO quantization experiments.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML configuration file.")
    args = parser.parse_args()

    configure_logging()
    config = load_config(args.config)
    set_random_seeds(config["experiment"].get("seed", 42), config["experiment"].get("deterministic", True))

    device = torch.device(config["experiment"].get("device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    results_dir = ensure_dir(config["paths"]["results_dir"])
    run_name = config["experiment"].get("run_name", "fno_run")
    output_dir = ensure_dir(Path(config["paths"]["checkpoints_dir"]) / run_name)

    # Build dataloaders and grab normalization state.
    train_loader, val_loader, test_loader, stats = create_dataloaders(
        config,
        seed=config["experiment"].get("seed", 42),
    )
    sample_batch = next(iter(train_loader))
    model = build_model(config, sample_batch).to(device)
    base_ckpt = config["paths"].get("base_checkpoint")
    if not base_ckpt:
        base_ckpt = config.get("quantization", {}).get("base_checkpoint")
    restored_stats = load_base_checkpoint(model, base_ckpt, device)
    if restored_stats is not None:
        stats = restored_stats
        train_loader, val_loader, test_loader, _ = create_dataloaders(
            config,
            seed=config["experiment"].get("seed", 42),
            stats=stats,
        )

    total_params, trainable_params = count_parameters(model)
    print(f"Model parameters: total={total_params:,} trainable={trainable_params:,}")

    strategy = instantiate_strategy(config)
    if strategy is not None:
        model = strategy.attach(model)
        calibrate_steps = config["quantization"].get("calibrate_steps", 0)
        if calibrate_steps > 0 and hasattr(strategy, "calibrate"):
            calibration_data = list(itertools.islice(train_loader, calibrate_steps))
            if calibration_data:
                strategy.calibrate(calibration_data)
            else:
                strategy.calibrate(train_loader)

    optimizer = Adam(
        model.parameters(),
        lr=config["optimization"]["lr"],
        weight_decay=config["optimization"].get("weight_decay", 0.0),
        betas=tuple(config["optimization"].get("betas", (0.9, 0.999))),
    )

    epochs = config["training"]["epochs"]
    grad_clip = config["training"].get("grad_clip", 0.0)
    best_val_mse = float("inf")
    best_checkpoint = output_dir / "best.ckpt"

    history = []
    if epochs == 0:
        val_metrics = evaluate_model(model, val_loader, device, stats)
        history.append({"epoch": 0, "train": {}, "val": val_metrics})
        save_checkpoint(model, optimizer, config, stats, best_checkpoint, run_name)
    else:
        for epoch in range(1, epochs + 1):
            train_metrics = train_epoch(model, train_loader, optimizer, device, strategy=strategy, grad_clip=grad_clip)
            val_metrics = evaluate_model(model, val_loader, device, stats)
            history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
            print(
                f"Epoch {epoch}: "
                f"train_loss={train_metrics['loss']:.4f} "
                f"val_mse={val_metrics['mse']:.4f} "
                f"val_mae={val_metrics['mae']:.4f}"
            )
            if val_metrics["mse"] < best_val_mse:
                best_val_mse = val_metrics["mse"]
                save_checkpoint(model, optimizer, config, stats, best_checkpoint, run_name)

    if best_checkpoint.exists():
        state = torch.load(best_checkpoint, map_location=device)
        model.load_state_dict(state["model_state"])

    test_metrics = evaluate_model(model, test_loader, device, stats)
    print("Test metrics:", json.dumps(test_metrics, indent=2))
    history.append({"test": test_metrics})

    results_path = results_dir / f"{run_name}.json"
    save_json(
        {
            "run_name": run_name,
            "history": history,
            "test": test_metrics,
            "config": config,
            "checkpoint": str(best_checkpoint),
        },
        results_path,
    )


if __name__ == "__main__":
    main()
