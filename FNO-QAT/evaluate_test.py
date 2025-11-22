"""Evaluate all trained models on TEST set.

Test set: month 37 (test_t: [37, 37])
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn as nn
from tqdm import tqdm

from quant_experiments.data import create_dataloaders
from quant_experiments.models import FNO2d
from quant_experiments.utils import configure_logging, load_config, set_random_seeds


def get_model_size_mb(model: nn.Module) -> float:
    """Calculate model size in MB."""
    param_size = 0
    buffer_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    return (param_size + buffer_size) / 1024**2


def load_model(config: Dict[str, Any], checkpoint_path: Path, device: torch.device) -> nn.Module:
    """Load FNO2d model from checkpoint."""
    model_cfg = config["model"].copy()
    model = FNO2d(**model_cfg).to(device)

    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)

        if "model_state" in state:
            model.load_state_dict(state["model_state"], strict=False)
        elif "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"], strict=False)
        elif "state_dict" in state:
            model.load_state_dict(state["state_dict"], strict=False)
        else:
            model.load_state_dict(state, strict=False)

    return model


def evaluate_on_test(
    model: nn.Module,
    test_loader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate model on test set."""
    model.eval()

    criterion_mse = nn.MSELoss()
    criterion_l1 = nn.L1Loss()

    total_mse = 0.0
    total_l1 = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="  Testing", leave=False):
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            grid = batch.get("grid")
            if grid is not None:
                grid = grid.to(device)

            output = model(x, grid=grid)

            batch_size = x.shape[0]

            # MSE
            mse = criterion_mse(output, y)
            total_mse += mse.item() * batch_size

            # L1 (MAE)
            l1 = criterion_l1(output, y)
            total_l1 += l1.item() * batch_size

            total_samples += batch_size

    avg_mse = total_mse / total_samples
    avg_l1 = total_l1 / total_samples
    rmse = avg_mse ** 0.5

    return {
        "mse": avg_mse,
        "rmse": rmse,
        "mae": avg_l1,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate models on TEST set")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--batch_size", type=int, default=8)

    args = parser.parse_args()

    configure_logging()

    project_root = Path(__file__).parent
    config = load_config(str(project_root / args.config))
    config["data"]["batch_size"] = args.batch_size

    set_random_seeds(42, True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print(f"\n{'=' * 80}")
    print(f"Test Set Evaluation")
    print(f"{'=' * 80}")
    print(f"Device: {device}")
    print(f"Test split: month {config['data']['split']['test_t']}")
    print(f"{'=' * 80}\n")

    # Create dataloaders - we only need test_loader
    _, _, test_loader, stats = create_dataloaders(config, seed=42)

    print(f"Test samples: {len(test_loader.dataset)}")
    print(f"Test batches: {len(test_loader)}")

    # Models to evaluate
    runs_dir = project_root / "runs"

    models_to_eval = [
        ("FP32 Baseline", runs_dir / "fno_fp32" / "best.ckpt"),
        ("APOT-QAT", runs_dir / "fno_apot_qat" / "best.ckpt"),
        ("PACT-QAT", runs_dir / "fno_pact_qat" / "best.ckpt"),
        ("AdaRound-PTQ", runs_dir / "fno_adaround_ptq" / "best.ckpt"),
        ("QDrop-QAT", runs_dir / "fno_qdrop_qat" / "best.ckpt"),
        ("Logarithmic FFT-QAT", runs_dir / "fno_logarithmic_qat" / "best.ckpt"),
        ("Freq-Adaptive FFT-QAT", runs_dir / "fno_frequency_adaptive_qat" / "best.ckpt"),
        ("Mixed Precision FFT-QAT", runs_dir / "fno_mixed_precision_qat" / "best.ckpt"),
    ]

    results = []

    for model_name, checkpoint_path in models_to_eval:
        print(f"\n{'-' * 80}")
        print(f"Evaluating: {model_name}")
        print(f"{'-' * 80}")

        if not checkpoint_path.exists():
            print(f"⚠ Checkpoint not found: {checkpoint_path}")
            print(f"Skipping...")
            continue

        # Load model
        try:
            model = load_model(config, checkpoint_path, device)
            model.eval()
        except Exception as e:
            print(f"✗ Failed to load model: {e}")
            continue

        model_size = get_model_size_mb(model)
        print(f"Model size: {model_size:.2f} MB")

        # Evaluate
        metrics = evaluate_on_test(model, test_loader, device)

        print(f"Test MSE:  {metrics['mse']:.6f}")
        print(f"Test RMSE: {metrics['rmse']:.6f}")
        print(f"Test MAE:  {metrics['mae']:.6f}")

        results.append({
            "name": model_name,
            "size_mb": model_size,
            "mse": metrics["mse"],
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
        })

    # Summary table
    print(f"\n{'=' * 80}")
    print(f"TEST SET RESULTS SUMMARY")
    print(f"{'=' * 80}")
    print(f"\nTest split: month 37 (1 month)")
    print(f"Metric: Lower is better\n")

    print(f"{'Model':<30} {'Size (MB)':<12} {'MSE':<12} {'RMSE':<12} {'MAE':<12}")
    print(f"{'-' * 30} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 12}")

    # Sort by MSE
    results_sorted = sorted(results, key=lambda x: x["mse"])

    for r in results_sorted:
        print(f"{r['name']:<30} {r['size_mb']:<12.2f} {r['mse']:<12.6f} {r['rmse']:<12.6f} {r['mae']:<12.6f}")

    # Find best model
    if results_sorted:
        best = results_sorted[0]
        print(f"\n{'-' * 80}")
        print(f"Best model: {best['name']}")
        print(f"  MSE:  {best['mse']:.6f}")
        print(f"  RMSE: {best['rmse']:.6f}")
        print(f"  MAE:  {best['mae']:.6f}")

        # Compare with FP32 baseline
        fp32_result = next((r for r in results if r["name"] == "FP32 Baseline"), None)
        if fp32_result and best["name"] != "FP32 Baseline":
            mse_diff = (best["mse"] - fp32_result["mse"]) / fp32_result["mse"] * 100
            print(f"\n  vs FP32 Baseline: {mse_diff:+.2f}% MSE")

    print(f"\n{'=' * 80}\n")


if __name__ == "__main__":
    main()
