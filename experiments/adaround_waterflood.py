"""AdaRound post-training quantization for the waterflood FNO.

This script:
  * loads the FP32 waterflood FNO checkpoint from experiments/checkpoints,
  * evaluates baseline validation metrics,
  * applies AdaRound PTQ to all Conv/Linear layers,
  * runs a calibration loop on a subset of training batches,
  * evaluates the quantized model and optionally writes a JSON summary.

Run example (from repo root, on the machine with GPU/CPU resources):

    python experiments/adaround_waterflood.py \\
        --checkpoint experiments/checkpoints/best_waterflood_fno.pt \\
        --device cuda \\
        --calib-batches 32 \\
        --rounding-iters 200 \\
        --output-json experiments/adaround_waterflood_summary.json
"""

from __future__ import annotations

import argparse
import json
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FNO_QAT_ROOT = PROJECT_ROOT / "FNO-QAT"
if FNO_QAT_ROOT.exists() and str(FNO_QAT_ROOT) not in sys.path:
    sys.path.insert(0, str(FNO_QAT_ROOT))

from experiments.train_waterflood import build_loaders, build_model, evaluate  # type: ignore
from utils.training_utils import LpLoss  # type: ignore
from quant_experiments.quant.adaround import AdaRoundQuantStrategy  # type: ignore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AdaRound PTQ for waterflood FNO checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "checkpoints" / "best_waterflood_fno.pt",
        help="Path to FP32 FNO checkpoint produced by train_waterflood.py.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override, e.g. 'cuda' or 'cpu'. Defaults to cuda if available.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Override DataLoader worker count (e.g. 4 on your main machine).",
    )
    parser.add_argument(
        "--calib-batches",
        type=int,
        default=32,
        help="Number of distinct training batches to use for AdaRound calibration.",
    )
    parser.add_argument(
        "--rounding-iters",
        type=int,
        default=200,
        help="Number of AdaRound optimisation iterations over the calibration set.",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=8,
        help="Weight quantization bit-width for AdaRound.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write a JSON with FP32 and AdaRound metrics.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found at {args.checkpoint}")

    state = torch.load(args.checkpoint, map_location="cpu")
    if "model_state" not in state or "args" not in state:
        raise RuntimeError("Checkpoint does not look like train_waterflood output (missing model_state/args).")

    saved_args: Dict[str, Any] = dict(state["args"])
    if args.num_workers is not None:
        saved_args["num_workers"] = args.num_workers
    # Ensure paths are Path objects where train_waterflood expects them.
    if "data_path" in saved_args:
        saved_args["data_path"] = PROJECT_ROOT / str(saved_args["data_path"])
    if "stats_path" in saved_args:
        saved_args["stats_path"] = PROJECT_ROOT / str(saved_args["stats_path"])
    if "output_dir" in saved_args:
        saved_args["output_dir"] = PROJECT_ROOT / str(saved_args["output_dir"])

    ns_args = SimpleNamespace(**saved_args)

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data and model
    train_loader, val_loader, stats = build_loaders(ns_args, device)
    model = build_model(train_loader, ns_args).to(device)
    model.load_state_dict(state["model_state"])

    lp_loss = LpLoss(d=3, reduction="mean")

    # Baseline FP32 metrics
    fp32_metrics = evaluate(model, val_loader, device, lp_loss, stats)
    print("FP32 validation metrics:", json.dumps(fp32_metrics, indent=2))

    # Configure AdaRound PTQ
    quant_cfg = {
        "bits": args.bits,
        "per_channel": True,
        "symmetric": True,
        "rounding_iters": args.rounding_iters,
        "rounding_reg": 1e-4,
    }
    strategy = AdaRoundQuantStrategy(quant_cfg)
    model_q = strategy.attach(model).to(device)

    # Calibration set
    print(f"Preparing calibration set from first {args.calib_batches} training batches...")
    calib_batches = list(itertools.islice(train_loader, args.calib_batches))
    if not calib_batches:
        raise RuntimeError("Calibration set is empty; check your dataset and calib-batches setting.")
    print(f"Calibration batches collected: {len(calib_batches)}")

    print(f"Running AdaRound calibration: rounding_iters={args.rounding_iters} ...")
    strategy.calibrate(calib_batches)
    print("AdaRound calibration completed.")

    # Evaluate quantized model
    adaround_metrics = evaluate(model_q, val_loader, device, lp_loss, stats)
    print("AdaRound PTQ validation metrics:", json.dumps(adaround_metrics, indent=2))

    if args.output_json is not None:
        out_path = args.output_json
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checkpoint": str(args.checkpoint),
            "device": str(device),
            "bits": args.bits,
            "calib_batches": args.calib_batches,
            "rounding_iters": args.rounding_iters,
            "fp32_val": fp32_metrics,
            "adaround_val": adaround_metrics,
        }
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"Wrote summary to {out_path}")


if __name__ == "__main__":
    main()

