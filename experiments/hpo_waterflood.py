import argparse
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import optuna
import torch
from torch.cuda.amp import GradScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.training_utils import LpLoss
from experiments.train_waterflood import (
    build_loaders,
    build_model,
    evaluate,
    set_seed,
    train_one_epoch,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Optuna HPO for WaterFlood FNO / QAT variants.")
    parser.add_argument("--data-path", type=Path, default=Path("data/cleaned_data_on_off_2.hdf5"))
    parser.add_argument("--stats-path", type=Path, default=Path("data/cleaned_data_on_off_2_stats.json"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit-train", type=int, default=64)
    parser.add_argument("--limit-val", type=int, default=32)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=1000)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--study-name", type=str, default="waterflood_hpo")
    parser.add_argument("--storage", type=str, default=None, help="Optuna storage URL.")
    parser.add_argument(
        "--quantize-modes",
        type=str,
        default="none,per_tensor,per_channel,int4_per_channel",
        help="Comma separated quantization modes to try.",
    )
    parser.add_argument("--prune", action="store_true")
    return parser.parse_args()


def build_base_config(args, device):
    return SimpleNamespace(
        data_path=args.data_path,
        stats_path=args.stats_path,
        output_dir=Path("experiments/hpo_checkpoints"),
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_fraction=args.val_fraction,
        num_workers=args.num_workers,
        device=str(device),
        lr=1e-3,
        weight_decay=1e-4,
        n_modes=(12, 24, 24),
        width=24,
        depth=4,
        seed=args.seed,
        limit_train=args.limit_train,
        limit_val=args.limit_val,
        grad_clip=args.grad_clip,
        log_interval=args.log_interval,
        quantize_mode="none",
        qat_activation_bits=8,
        qat_weight_bits=8,
    )


def objective(trial, base_config, device, quant_modes):
    cfg = copy.deepcopy(base_config)
    cfg.batch_size = trial.suggest_categorical("batch_size", [1, 2, 4])
    cfg.lr = trial.suggest_float("lr", 5e-4, 5e-3, log=True)
    cfg.weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    cfg.grad_clip = trial.suggest_float("grad_clip", 0.5, 2.0)
    cfg.width = trial.suggest_categorical("width", [16, 24, 32])
    cfg.depth = trial.suggest_int("depth", 3, 6)
    cfg.n_modes = (
        trial.suggest_int("n_modes_t", 8, 20, step=4),
        trial.suggest_int("n_modes_x", 16, 40, step=8),
        trial.suggest_int("n_modes_y", 16, 40, step=8),
    )
    cfg.quantize_mode = trial.suggest_categorical("quantize_mode", quant_modes)

    if cfg.quantize_mode == "none":
        cfg.qat_activation_bits = 8
        cfg.qat_weight_bits = 8
    elif cfg.quantize_mode in {"per_tensor", "per_channel"}:
        cfg.qat_activation_bits = 8
        cfg.qat_weight_bits = trial.suggest_categorical("qat_weight_bits", [6, 8])
    else:
        cfg.qat_activation_bits = trial.suggest_int("qat_activation_bits", 4, 8, step=2)
        cfg.qat_weight_bits = trial.suggest_int("qat_weight_bits", 4, 8, step=2)

    set_seed(cfg.seed + trial.number)

    train_loader, val_loader, stats = build_loaders(cfg, device)
    model = build_model(train_loader, cfg).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = GradScaler(enabled=device.type == "cuda")
    lp_loss = LpLoss(d=3, reduction="mean")

    best_val = float("inf")

    try:
        for epoch in range(cfg.epochs):
            train_one_epoch(
                model,
                train_loader,
                optimizer,
                scaler,
                device,
                lp_loss,
                grad_clip=cfg.grad_clip,
                log_interval=cfg.log_interval,
                tqdm_desc=f"train_t{trial.number:02d}",
                disable_tqdm=True,
            )
            val_metrics = evaluate(model, val_loader, device, lp_loss, stats, report_physical=False)
            best_val = min(best_val, val_metrics["mse"])

            scheduler.step()

            trial.report(best_val, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
    finally:
        if hasattr(train_loader, "dataset"):
            train_loader.dataset.close()
        if hasattr(val_loader, "dataset"):
            val_loader.dataset.close()
        del model
        torch.cuda.empty_cache()

    return best_val


def main():
    args = parse_args()
    device = torch.device(args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    quant_modes = [mode.strip() for mode in args.quantize_modes.split(",") if mode.strip()]

    base_config = build_base_config(args, device)
    base_config.output_dir.mkdir(parents=True, exist_ok=True)

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner = optuna.pruners.MedianPruner() if args.prune else optuna.pruners.NopPruner()

    study = optuna.create_study(
        study_name=args.study_name,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        storage=args.storage,
        load_if_exists=args.storage is not None,
    )

    study.optimize(lambda trial: objective(trial, base_config, device, quant_modes), n_trials=args.trials)

    print("Best trial:", study.best_trial.number)
    print("  MSE:", study.best_value)
    print("  Params:")
    for key, value in study.best_trial.params.items():
        print(f"    {key}: {value}")


if __name__ == "__main__":
    main()
