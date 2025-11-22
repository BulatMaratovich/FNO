import argparse
import copy
import json
import math
import random
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from neuralop.models import FNO
except ImportError:  # pragma: no cover - fallback for older installations
    from neuraloperator.neuralop.models import FNO  # type: ignore

from utils.training_utils import LpLoss
from utils.waterflood_dataset import WaterFloodDataset
from utils.qat import QATConfig, convert_fno_qat, prepare_fno_qat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train FNO on water-flood HDF5 dataset.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/cleaned_data_on_off_2.hdf5"),
        help="Path to the HDF5 dataset.",
    )
    parser.add_argument(
        "--stats-path",
        type=Path,
        default=Path("data/cleaned_data_on_off_2_stats.json"),
        help="JSON file with dataset/source normalisation statistics.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/checkpoints"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default=None, help="Override device, e.g. cuda:0 or cpu.")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--n-modes", type=int, nargs=3, default=(12, 24, 24))
    parser.add_argument("--width", type=int, default=24, help="Hidden channel width inside FNO blocks.")
    parser.add_argument("--depth", type=int, default=4, help="Number of spectral layers.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-train", type=int, default=None, help="Optional cap on training samples.")
    parser.add_argument("--limit-val", type=int, default=None, help="Optional cap on validation samples.")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument(
        "--quantize-mode",
        type=str,
        default="none",
        choices=["none", "per_tensor", "per_channel", "int4_per_tensor", "int4_per_channel"],
        help="Quantization aware training regime.",
    )
    parser.add_argument("--qat-activation-bits", type=int, default=8)
    parser.add_argument("--qat-weight-bits", type=int, default=8)
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_indices(n_total: int, val_fraction: float, seed: int) -> Tuple[Sequence[int], Sequence[int]]:
    indices = list(range(n_total))
    rng = random.Random(seed)
    rng.shuffle(indices)

    val_count = int(math.ceil(n_total * val_fraction))
    val_idx = indices[:val_count]
    train_idx = indices[val_count:]
    return train_idx, val_idx


def build_loaders(args, device) -> Tuple[DataLoader, DataLoader, dict]:
    stats = json.loads(args.stats_path.read_text()) if args.stats_path.exists() else None
    base_dataset = WaterFloodDataset(args.data_path, stats=stats)

    train_idx, val_idx = split_indices(len(base_dataset), args.val_fraction, args.seed)
    if args.limit_train is not None:
        train_idx = train_idx[: args.limit_train]
    if args.limit_val is not None:
        val_idx = val_idx[: args.limit_val]

    train_dataset = WaterFloodDataset(args.data_path, indices=train_idx, stats=stats)
    val_dataset = WaterFloodDataset(args.data_path, indices=val_idx, stats=stats)

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }

    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=False, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, drop_last=False, **loader_kwargs)

    return train_loader, val_loader, stats


def build_model(train_loader: DataLoader, args):
    sample = next(iter(train_loader))
    in_channels = sample["inputs"].shape[1]
    out_channels = sample["targets"].shape[1]

    model = FNO(
        in_channels=in_channels,
        out_channels=out_channels,
        n_modes=tuple(args.n_modes),
        hidden_channels=args.width,
        n_layers=args.depth,
        factorization="tucker",  # helps memory usage for large grids
    )

    if args.quantize_mode != "none":
        qat_cfg = QATConfig(
            mode=args.quantize_mode,
            activation_bits=args.qat_activation_bits,
            weight_bits=args.qat_weight_bits,
        )
        example_inputs = (sample["inputs"],)
        model = prepare_fno_qat(model, example_inputs=example_inputs, cfg=qat_cfg)
    return model


def train_one_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device,
    lp_loss,
    grad_clip,
    log_interval,
    tqdm_desc: str = "train",
    disable_tqdm: bool = False,
):
    model.train()
    total_loss = 0.0
    total_batches = 0

    progress = tqdm(loader, desc=tqdm_desc, leave=False, disable=disable_tqdm)
    for batch_idx, batch in enumerate(progress, start=1):
        inputs = batch["inputs"].to(device)
        targets = batch["targets"].to(device)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=device.type == "cuda"):
            preds = model(inputs)
            loss = F.mse_loss(preds, targets)

        scaler.scale(loss).backward()

        if grad_clip is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        total_batches += 1

        if batch_idx % log_interval == 0:
            progress.set_postfix(loss=total_loss / total_batches, lp=lp_loss(preds, targets).item())

    return total_loss / max(total_batches, 1)


def evaluate(
    model,
    loader,
    device,
    lp_loss,
    stats: Optional[dict],
    report_physical: bool = True,
):
    model.eval()
    total_loss = 0.0
    total_lp = 0.0
    total_batches = 0

    if stats is not None:
        sat_mean = torch.tensor(stats["dataset"]["mean"]).to(device).view(-1, 1, 1, 1)
        sat_std = torch.tensor(stats["dataset"]["std"]).to(device).view(-1, 1, 1, 1)
    else:
        sat_mean = sat_std = None

    with torch.no_grad():
        for batch in loader:
            inputs = batch["inputs"].to(device)
            targets = batch["targets"].to(device)
            preds = model(inputs)

            loss = F.mse_loss(preds, targets)
            total_loss += loss.item()
            total_lp += lp_loss(preds, targets).item()
            total_batches += 1

    metrics = {
        "mse": total_loss / max(total_batches, 1),
        "rel_l2": total_lp / max(total_batches, 1),
    }

    if report_physical and sat_mean is not None and sat_std is not None:
        # Undo normalisation to report RMSE in physical units.
        rmse = 0.0
        total_samples = 0
        with torch.no_grad():
            for batch in loader:
                inputs = batch["inputs"].to(device)
                targets = batch["targets"].to(device)
                preds = model(inputs)
                preds_phys = preds * sat_std + sat_mean
                targets_phys = targets * sat_std + sat_mean
                rmse += torch.sqrt(F.mse_loss(preds_phys, targets_phys)).item()
                total_samples += 1
        metrics["rmse_physical"] = rmse / max(total_samples, 1)

    return metrics


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(
        args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    train_loader, val_loader, stats = build_loaders(args, device)
    model = build_model(train_loader, args).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler(enabled=device.type == "cuda")
    lp_loss = LpLoss(d=3, reduction="mean")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_mse = float("inf")
    best_state = None
    best_path = args.output_dir / "best_waterflood_fno.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            lp_loss,
            grad_clip=args.grad_clip,
            log_interval=args.log_interval,
        )
        val_metrics = evaluate(model, val_loader, device, lp_loss, stats)
        scheduler.step()

        print(
            f"Epoch {epoch:03d} | "
            f"train_mse={train_loss:.4e} | "
            f"val_mse={val_metrics['mse']:.4e} | "
            f"val_rel_l2={val_metrics['rel_l2']:.4e} | "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )
        if "rmse_physical" in val_metrics:
            print(f"           | val_rmse_physical={val_metrics['rmse_physical']:.4e}")

        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "args": vars(args),
        }
        torch.save(checkpoint, args.output_dir / f"checkpoint_epoch_{epoch:03d}.pt")

        if val_metrics["mse"] < best_mse:
            best_mse = val_metrics["mse"]
            best_state = copy.deepcopy(model.state_dict())
            torch.save(checkpoint, best_path)
            print(f"Saved new best checkpoint to {best_path}")

    print(f"Training finished. Best validation MSE: {best_mse:.4e}")

    if args.quantize_mode != "none" and best_state is not None:
        model.cpu()
        model.load_state_dict(best_state)
        quantized_model = convert_fno_qat(model)
        quant_path = args.output_dir / "best_waterflood_fno_quantized.pt"
        torch.save({"model_state": quantized_model.state_dict(), "args": vars(args)}, quant_path)
        print(f"Saved quantized checkpoint to {quant_path}")


if __name__ == "__main__":
    main()
