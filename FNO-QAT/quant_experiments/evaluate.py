"""Evaluation utilities for trained FNO models."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict

import torch
from torch import nn

from .data import NormalizationStats, create_dataloaders
from .models import FNO2d
from .utils import configure_logging, load_config, move_batch_to_device, save_json, ensure_dir


def _build_model(config: Dict[str, Any], sample_batch: Dict[str, torch.Tensor]) -> FNO2d:
    model_cfg = config["model"].copy()
    use_grid = model_cfg.get("use_grid", True)
    base_channels = sample_batch["x"].shape[1]
    model_cfg["in_channels"] = base_channels
    return FNO2d(**model_cfg)


def evaluate_model(model: nn.Module, dataloader, device: torch.device, stats: NormalizationStats) -> Dict[str, float]:
    model.eval()
    mse_sum = 0.0
    mae_sum = 0.0
    total = 0
    target_sum = 0.0
    target_sum_sq = 0.0

    with torch.no_grad():
        for batch in dataloader:
            batch = move_batch_to_device(batch, device)
            preds_norm = model(batch["x"], grid=batch.get("grid"))
            target_norm = batch["y"]
            preds = stats.denormalize_dataset(preds_norm)
            targets = stats.denormalize_dataset(target_norm)

            diff = preds - targets
            mse_sum += diff.pow(2).sum().item()
            mae_sum += diff.abs().sum().item()
            total += diff.numel()
            target_sum += targets.sum().item()
            target_sum_sq += targets.pow(2).sum().item()

    mse = mse_sum / max(total, 1)
    mae = mae_sum / max(total, 1)
    rmse = math.sqrt(mse)
    var = target_sum_sq / max(total, 1) - (target_sum / max(total, 1)) ** 2
    r2 = 1 - mse / (var + 1e-8)
    return {"mse": mse, "mae": mae, "rmse": rmse, "r2": r2}


def _load_norm_state(state: Dict[str, Any], fallback: NormalizationStats) -> NormalizationStats:
    if "norm_state" not in state:
        return fallback
    norm_state = state["norm_state"]
    return NormalizationStats(
        dataset_mean=torch.tensor(norm_state["dataset_mean"]),
        dataset_std=torch.tensor(norm_state["dataset_std"]),
        source_mean=torch.tensor(norm_state["source_mean"]),
        source_std=torch.tensor(norm_state["source_std"]),
        perm_min=torch.tensor(norm_state["perm_min"]),
        perm_max=torch.tensor(norm_state["perm_max"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained FNO checkpoint.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint (defaults to runs/<run>/best.ckpt).")
    args = parser.parse_args()

    configure_logging()
    config = load_config(args.config)
    device = torch.device(config["experiment"].get("device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    run_name = config["experiment"].get("run_name", "fno_run")
    default_ckpt = Path(config["paths"]["checkpoints_dir"]) / run_name / "best.ckpt"
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else default_ckpt

    ckpt_state = torch.load(checkpoint_path, map_location="cpu") if checkpoint_path.exists() else None
    stats = NormalizationStats.from_json(config["paths"]["stats_path"])
    if ckpt_state is not None:
        stats = _load_norm_state(ckpt_state, stats)

    train_loader, val_loader, test_loader, _ = create_dataloaders(
        config,
        seed=config["experiment"].get("seed", 42),
        stats=stats,
    )
    sample_batch = next(iter(train_loader))
    model = _build_model(config, sample_batch).to(device)

    if ckpt_state is None:
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
    model.load_state_dict(ckpt_state["model_state"])

    val_metrics = evaluate_model(model, val_loader, device, stats)
    test_metrics = evaluate_model(model, test_loader, device, stats)
    print("Validation:", json.dumps(val_metrics, indent=2))
    print("Test:", json.dumps(test_metrics, indent=2))

    results_dir = ensure_dir(config["paths"]["results_dir"])
    results_path = results_dir / f"{run_name}.json"
    save_json(
        {
            "run_name": run_name,
            "val": val_metrics,
            "test": test_metrics,
            "config": config,
            "checkpoint": str(checkpoint_path),
        },
        results_path,
    )


if __name__ == "__main__":
    main()
