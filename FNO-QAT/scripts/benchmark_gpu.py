"""Benchmark GPU latency/throughput for trained checkpoints."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Dict, Tuple

from contextlib import nullcontext

import numpy as np
import torch
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from quant_experiments.data import NormalizationStats, create_dataloaders
from quant_experiments.evaluate import _build_model
from quant_experiments.train import instantiate_strategy
from quant_experiments.utils import configure_logging, load_config, ensure_dir


def _load_checkpoint(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {path}")
    return torch.load(path, map_location="cpu")


def _extract_stats(state: Dict, config: Dict) -> NormalizationStats:
    if "norm_state" in state:
        ns = state["norm_state"]
        return NormalizationStats(
            dataset_mean=torch.tensor(ns["dataset_mean"]),
            dataset_std=torch.tensor(ns["dataset_std"]),
            source_mean=torch.tensor(ns["source_mean"]),
            source_std=torch.tensor(ns["source_std"]),
            perm_min=torch.tensor(ns["perm_min"]),
            perm_max=torch.tensor(ns["perm_max"]),
        )
    return NormalizationStats.from_json(config["paths"]["stats_path"])


def _bench_once(
    model,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    num_iters: int = 100,
    use_amp: bool = False,
) -> Tuple[float, float]:
    x = batch["x"].to(device, non_blocking=True)
    grid = batch.get("grid")
    grid = grid.to(device, non_blocking=True) if grid is not None else None
    timings = []
    torch.cuda.synchronize()
    amp_ctx = nullcontext()
    if use_amp and device.type == "cuda":
        # Use recommended torch.amp API; keep FFT in float32 inside model.
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16)
    with torch.no_grad(), amp_ctx:
        for _ in range(10):  # warmup
            _ = model(x, grid=grid)
        torch.cuda.synchronize()
        for _ in range(num_iters):
            start = time.perf_counter()
            _ = model(x, grid=grid)
            torch.cuda.synchronize()
            end = time.perf_counter()
            timings.append((end - start) * 1000.0)
    p50, p95 = np.percentile(timings, [50, 95])
    return float(p50), float(p95)


def benchmark(
    config_path: str,
    checkpoint: str,
    batch_sizes=(1, 8),
    use_amp: bool = False,
) -> Dict[str, Dict[str, float]]:
    config = load_config(config_path)
    device = torch.device(config["experiment"].get("device", "cuda"))
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("GPU benchmarking requires CUDA.")

    ckpt_path = Path(checkpoint)
    state = _load_checkpoint(ckpt_path)
    stats = _extract_stats(state, config)

    results: Dict[str, Dict[str, float]] = {}
    for bs in batch_sizes:
        cfg_copy = copy.deepcopy(config)
        cfg_copy["data"]["batch_size"] = bs
        _, _, test_loader, _ = create_dataloaders(cfg_copy, seed=cfg_copy["experiment"].get("seed", 42), stats=stats)
        sample_batch = next(iter(test_loader))
        model = _build_model(cfg_copy, sample_batch).to(device)

        # If a quantization strategy is configured, re-attach it so the model
        # architecture matches the checkpoint (which may include wrapped modules).
        strategy = instantiate_strategy(cfg_copy)
        if strategy is not None:
            model = strategy.attach(model).to(device)

        model.load_state_dict(state["model_state"], strict=True)
        model.eval()
        p50, p95 = _bench_once(model, sample_batch, device, use_amp=use_amp)
        throughput = bs * 1000.0 / p50 if p50 > 0 else 0.0
        results[f"bs{bs}"] = {"p50_ms": p50, "p95_ms": p95, "throughput_fps": throughput}
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark GPU latency for FNO.")
    parser.add_argument("--config", required=True, help="Path to config yaml.")
    parser.add_argument("--checkpoint", required=True, help="Path to trained checkpoint.")
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Use torch.cuda.amp.autocast (FP16) during benchmarking.",
    )
    args = parser.parse_args()

    configure_logging()
    metrics = benchmark(args.config, args.checkpoint, use_amp=args.amp)
    config = load_config(args.config)
    run_name = config["experiment"].get("run_name", "fno_run")
    results_dir = ensure_dir(config["paths"]["results_dir"])
    output_path = results_dir / f"{run_name}_benchmark.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
