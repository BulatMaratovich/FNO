"""Profile FNO training or evaluation to identify performance bottlenecks."""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any, Dict

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from quant_experiments.data import create_dataloaders
from quant_experiments.train import build_model
from quant_experiments.utils import (
    configure_logging,
    ensure_dir,
    load_config,
    move_batch_to_device,
    set_random_seeds,
)


def _load_model(config: Dict[str, Any], sample_batch: Dict[str, torch.Tensor], checkpoint: str | None, device: torch.device) -> nn.Module:
    model = build_model(config, sample_batch).to(device)
    if checkpoint:
        ckpt_path = Path(checkpoint)
        if ckpt_path.exists():
            state = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(state["model_state"], strict=False)
            print(f"Loaded checkpoint from {ckpt_path}")
        else:
            print(f"Warning: checkpoint not found at {ckpt_path}")
    return model


def _run_step(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    phase: str,
    optimizer: torch.optim.Optimizer | None,
    criterion: nn.Module | None,
) -> float:
    batch = move_batch_to_device(batch, device)
    x = batch["x"]
    grid = batch.get("grid")
    y = batch.get("y")

    if phase == "train":
        assert optimizer is not None and criterion is not None
        optimizer.zero_grad(set_to_none=True)
        outputs = model(x, grid=grid)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        return float(loss.detach().cpu())
    with torch.no_grad():
        outputs = model(x, grid=grid)
        if y is not None:
            return float(nn.functional.mse_loss(outputs, y).detach().cpu())
        return 0.0


def profile_model(
    config: Dict[str, Any],
    checkpoint: str | None,
    phase: str,
    wait_steps: int,
    warmup_steps: int,
    active_steps: int,
    trace_dir: str | None,
    batch_size: int | None,
    print_top: int,
    num_workers: int | None,
    summary_json: str | None,
    summary_table: str | None,
) -> None:
    if batch_size is not None:
        config.setdefault("data", {})
        config["data"]["batch_size"] = batch_size
    if num_workers is not None:
        config.setdefault("data", {})
        config["data"]["num_workers"] = num_workers

    seed = config["experiment"].get("seed", 42)
    set_random_seeds(seed, config["experiment"].get("deterministic", True))

    device_choice = config["experiment"].get("device", "cpu")
    device = torch.device(device_choice)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available, falling back to CPU.")
        device = torch.device("cpu")

    train_loader, val_loader, _, _ = create_dataloaders(config, seed=seed)
    reference_loader = train_loader if phase == "train" else val_loader
    sample_batch = next(iter(train_loader))
    model = _load_model(config, sample_batch, checkpoint, device)
    if phase == "train":
        model.train()
    else:
        model.eval()

    optimizer: torch.optim.Optimizer | None = None
    criterion: nn.Module | None = None
    if phase == "train":
        opt_cfg = config.get("optimization", {})
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=opt_cfg.get("lr", 1e-3),
            weight_decay=opt_cfg.get("weight_decay", 0.0),
            betas=tuple(opt_cfg.get("betas", (0.9, 0.999))),
        )
        criterion = nn.MSELoss()

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    total_steps = wait_steps + warmup_steps + active_steps
    prof_schedule = schedule(wait=wait_steps, warmup=warmup_steps, active=active_steps, repeat=1)
    trace_handler = tensorboard_trace_handler(trace_dir) if trace_dir else None

    iterator = iter(reference_loader)

    print(
        f"Profiling phase='{phase}' on device={device} "
        f"(wait={wait_steps}, warmup={warmup_steps}, active={active_steps}, batch_size={reference_loader.batch_size})."
    )

    with profile(
        activities=activities,
        schedule=prof_schedule,
        on_trace_ready=trace_handler,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        for step in range(total_steps):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(reference_loader)
                batch = next(iterator)

            _ = _run_step(model, batch, device, phase, optimizer, criterion)
            prof.step()

    sort_key = "self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"

    print("\n=== Operator-level statistics ===")
    op_view = prof.key_averages()
    op_table = op_view.table(sort_by=sort_key, row_limit=print_top)
    print(op_table)

    print("\n=== Module-level view (grouped) ===")
    module_view = prof.key_averages(group_by_input_shape=True)
    print(module_view.table(sort_by=sort_key, row_limit=print_top))

    if summary_table:
        table_path = Path(summary_table)
        table_path.parent.mkdir(parents=True, exist_ok=True)
        table_path.write_text(op_table)
        print(f"\nSaved operator-level table to: {table_path}")

    if summary_json:
        import json

        summary_path = Path(summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)

        # Save exactly what is printed in the Operator-level table (top-N rows).
        sorted_events = sorted(
            op_view,
            key=lambda evt: float(getattr(evt, sort_key, 0.0) or 0.0),
            reverse=True,
        )

        records = []
        for evt in sorted_events[:print_top]:
            cpu_total_us = float(getattr(evt, "cpu_time_total", 0.0) or 0.0)
            self_cpu_total_us = float(getattr(evt, "self_cpu_time_total", 0.0) or 0.0)
            cuda_total_us = float(getattr(evt, "cuda_time_total", 0.0) or 0.0)
            self_cuda_total_us = float(getattr(evt, "self_cuda_time_total", 0.0) or 0.0)
            if cuda_total_us == 0.0 and self_cuda_total_us > 0.0:
                cuda_total_us = self_cuda_total_us

            records.append(
                {
                    "name": evt.key,
                    "count": int(getattr(evt, "count", 0)),
                    "cpu_time_total_ms": cpu_total_us / 1000.0,
                    "self_cpu_time_total_ms": self_cpu_total_us / 1000.0,
                    "cuda_time_total_ms": cuda_total_us / 1000.0,
                    "self_cuda_time_total_ms": self_cuda_total_us / 1000.0,
                }
            )

        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        print(f"\nSaved operator-level summary to: {summary_path}")

    if trace_dir:
        print(f"Chrome traces and TensorBoard logs were written to: {trace_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile FNO model execution.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML configuration file.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint to load weights.")
    parser.add_argument("--phase", choices=["train", "eval"], default="eval", help="Profile training or evaluation.")
    parser.add_argument("--wait", type=int, default=2, help="Profiler wait steps before warmup.")
    parser.add_argument("--warmup", type=int, default=2, help="Profiler warmup steps.")
    parser.add_argument("--active", type=int, default=10, help="Profiler active steps to record.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size for profiling.")
    parser.add_argument("--trace-dir", type=str, default=None, help="Directory to dump TensorBoard traces.")
    parser.add_argument("--print-top", type=int, default=25, help="Number of rows to print per profiler table.")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Override DataLoader worker count (default=0 for sandbox friendliness).",
    )
    parser.add_argument(
        "--summary-json",
        type=str,
        default=None,
        help="Optional path to save grouped module-level stats as compact JSON.",
    )
    parser.add_argument(
        "--summary-table",
        type=str,
        default=None,
        help="Optional path to save the printed operator-level table as plain text.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging()
    config = load_config(args.config)
    trace_path = None
    if args.trace_dir:
        trace_path = str(ensure_dir(args.trace_dir))
    profile_model(
        config,
        checkpoint=args.checkpoint,
        phase=args.phase,
        wait_steps=args.wait,
        warmup_steps=args.warmup,
        active_steps=args.active,
        trace_dir=trace_path,
        batch_size=args.batch_size,
        print_top=args.print_top,
        num_workers=args.num_workers,
        summary_json=args.summary_json,
        summary_table=args.summary_table,
    )


if __name__ == "__main__":
    main()
