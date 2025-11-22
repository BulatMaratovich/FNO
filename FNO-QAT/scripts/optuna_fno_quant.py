"""Simple Optuna sweep for FNO hyperparameters and quantization settings."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch

try:
    import optuna
except ImportError as exc:  # pragma: no cover - optional dependency
    raise SystemExit("Optuna is required for this script. Install via `pip install optuna`.") from exc

from quant_experiments.data import create_dataloaders
from quant_experiments.evaluate import evaluate_model
from quant_experiments.models import FNO2d
from quant_experiments.train import instantiate_strategy, train_epoch
from quant_experiments.utils import configure_logging, load_config, set_random_seeds


def build_model(config, sample_batch):
    model_cfg = config["model"].copy()
    use_grid = model_cfg.get("use_grid", True)
    base_channels = sample_batch["x"].shape[1]
    model_cfg["in_channels"] = base_channels
    return FNO2d(**model_cfg)


def objective(trial: optuna.Trial, base_config: dict, device: torch.device, max_epochs: int):
    config = copy.deepcopy(base_config)
    config["experiment"]["run_name"] = f"optuna_trial_{trial.number}"

    config["model"]["width"] = trial.suggest_categorical("width", [48, 64, 80, 96])
    config["model"]["n_layers"] = trial.suggest_int("n_layers", 3, 6)
    config["model"]["modes1"] = trial.suggest_categorical("modes1", [8, 12, 16, 20])
    config["model"]["modes2"] = trial.suggest_categorical("modes2", [8, 12, 16, 20])

    q_cfg = config.get("quantization", {})
    q_cfg["method"] = q_cfg.get("method", "lsq")
    q_cfg["bits"] = trial.suggest_int("bits", 4, 8)
    q_cfg["activation_bits"] = trial.suggest_int("activation_bits", 4, 8)
    q_cfg["per_channel"] = trial.suggest_categorical("per_channel", [True, False])
    q_cfg["activation_per_channel"] = trial.suggest_categorical("activation_per_channel", [True, False])
    q_cfg["alpha_init"] = trial.suggest_float("alpha_init", 2.0, 8.0)
    config["quantization"] = q_cfg
    config["training"]["epochs"] = max_epochs

    train_loader, val_loader, _, stats = create_dataloaders(config, seed=config["experiment"].get("seed", 42))
    sample_batch = next(iter(train_loader))
    model = build_model(config, sample_batch).to(device)

    strategy = instantiate_strategy(config)
    if strategy is not None:
        model = strategy.attach(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["optimization"]["lr"])

    for epoch in range(max_epochs):
        train_epoch(model, train_loader, optimizer, device, strategy=strategy, grad_clip=config["training"].get("grad_clip", 0.0))
        if strategy is not None and hasattr(strategy, "step"):
            strategy.step()

    val_metrics = evaluate_model(model, val_loader, device, stats)
    return val_metrics["mse"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna sweep for FNO-QAT.")
    parser.add_argument("--config", required=True, help="Base config path.")
    parser.add_argument("--trials", type=int, default=10, help="Number of Optuna trials.")
    parser.add_argument("--epochs", type=int, default=1, help="Epochs per trial.")
    args = parser.parse_args()

    configure_logging()
    base_config = load_config(args.config)
    set_random_seeds(base_config["experiment"].get("seed", 42))
    device = torch.device(base_config["experiment"].get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    study = optuna.create_study(direction="minimize")
    study.optimize(lambda t: objective(t, base_config, device, args.epochs), n_trials=args.trials)
    print("Best trial:", study.best_trial.number, "value:", study.best_trial.value)


if __name__ == "__main__":
    main()
