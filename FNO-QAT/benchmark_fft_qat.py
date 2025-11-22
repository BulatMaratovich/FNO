"""Benchmark FFT-QAT models against FP32 baseline.

Compares:
- FP32 baseline
- Frequency-Adaptive QAT
- Logarithmic QAT
- Mixed Precision QAT
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn as nn
from tqdm import tqdm

from quant_experiments.data import create_dataloaders
from quant_experiments.models import FNO2d
from quant_experiments.utils import configure_logging, load_config, set_random_seeds
from train_fft_qat import FNO2d_FFT_QAT


def get_model_size_mb(model: nn.Module) -> float:
    """Calculate model size in MB."""
    param_size = 0
    buffer_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    return (param_size + buffer_size) / 1024**2


def disable_quantization(model: nn.Module) -> None:
    """Disable fake quantization for faster inference.

    QAT models use fake quantization during training, but for inference
    we can disable it to get FP32-like speed with QAT-trained weights.
    """
    for module in model.modules():
        if hasattr(module, 'quantize_enabled'):
            module.quantize_enabled = False


def enable_quantization(model: nn.Module) -> None:
    """Re-enable fake quantization."""
    for module in model.modules():
        if hasattr(module, 'quantize_enabled'):
            module.quantize_enabled = True


def load_fp32_model(config: Dict[str, Any], checkpoint_path: Path, device: torch.device) -> nn.Module:
    """Load FP32 baseline model."""
    model_cfg = config["model"].copy()
    model = FNO2d(**model_cfg).to(device)

    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)

        if "model_state" in state:
            model.load_state_dict(state["model_state"], strict=False)
        elif "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"], strict=False)
        else:
            model.load_state_dict(state, strict=False)

    return model


def load_fft_qat_model(
    config: Dict[str, Any],
    checkpoint_path: Path,
    fft_type: str,
    device: torch.device,
    n_bands: int = 4,
) -> nn.Module:
    """Load FFT-QAT model."""
    model_cfg = config["model"].copy()
    # Remove unsupported parameters
    model_cfg.pop("dropout", None)

    model = FNO2d_FFT_QAT(
        **model_cfg,
        fft_layer_type=fft_type,
        n_bands=n_bands,
    ).to(device)

    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)

        if "model_state" in state:
            model.load_state_dict(state["model_state"], strict=False)
        elif "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"], strict=False)
        else:
            model.load_state_dict(state, strict=False)

    return model


def evaluate_accuracy(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate model accuracy."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            grid = batch.get("grid")
            if grid is not None:
                grid = grid.to(device)

            output = model(x, grid=grid)
            loss = criterion(output, y)

            total_loss += loss.item()
            num_batches += 1

    avg_loss = total_loss / num_batches
    return {"test_loss": avg_loss}


def benchmark_latency(
    model: nn.Module,
    dataloader,
    device: torch.device,
    num_iterations: int = 100,
) -> Dict[str, float]:
    """Benchmark model latency."""
    model.eval()

    # Warmup
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= 10:
                break
            x = batch["x"].to(device)
            grid = batch.get("grid")
            if grid is not None:
                grid = grid.to(device)
            _ = model(x, grid=grid)

    # Benchmark
    times = []
    total_samples = 0

    with torch.no_grad():
        iterator = iter(dataloader)
        for i in tqdm(range(num_iterations), desc="Benchmarking", leave=False):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(dataloader)
                batch = next(iterator)

            x = batch["x"].to(device)
            grid = batch.get("grid")
            if grid is not None:
                grid = grid.to(device)

            batch_size = x.shape[0]

            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()
            _ = model(x, grid=grid)

            if device.type == "cuda":
                torch.cuda.synchronize()

            end = time.perf_counter()

            times.append(end - start)
            total_samples += batch_size

    # Skip first few for stability
    times = times[5:] if len(times) > 5 else times
    avg_latency_ms = (sum(times) / len(times)) * 1000
    std_latency_ms = (torch.tensor(times).std().item()) * 1000
    throughput = total_samples / sum(times)

    return {
        "avg_latency_ms": avg_latency_ms,
        "std_latency_ms": std_latency_ms,
        "throughput_samples_per_sec": throughput,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FFT-QAT models")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size for benchmarking",
    )
    parser.add_argument(
        "--num_iterations",
        type=int,
        default=100,
        help="Number of benchmark iterations",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to use",
    )
    parser.add_argument(
        "--fp32_checkpoint",
        type=str,
        default="runs/fno_fp32/best.ckpt",
        help="Path to FP32 checkpoint",
    )

    args = parser.parse_args()

    configure_logging()

    # Setup paths
    project_root = Path(__file__).parent
    config_path = project_root / args.config

    # Load config
    config = load_config(str(config_path))
    config["data"]["batch_size"] = args.batch_size

    set_random_seeds(42, True)

    # Device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print(f"\n{'=' * 80}")
    print(f"FFT-QAT Benchmark")
    print(f"{'=' * 80}")
    print(f"Device: {device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Iterations: {args.num_iterations}")
    print(f"{'=' * 80}\n")

    # Create dataloaders
    _, _, test_loader, _ = create_dataloaders(config, seed=42)

    # Loss criterion
    criterion = nn.MSELoss()

    # Models to benchmark
    # Note: QAT models are tested both with and without fake quantization
    # - "with quant": fake quantization enabled (slower due to extra ops)
    # - "no quant": fake quantization disabled (same speed as FP32, but QAT-trained weights)
    models_info = [
        {
            "name": "FP32 Baseline",
            "type": "fp32",
            "checkpoint": project_root / args.fp32_checkpoint,
            "disable_quant": False,
        },
        {
            "name": "Logarithmic QAT (no quant)",
            "type": "logarithmic",
            "checkpoint": project_root / "runs" / "fno_logarithmic_qat" / "best.ckpt",
            "disable_quant": True,  # Disable for fast inference
        },
        {
            "name": "Logarithmic QAT (with quant)",
            "type": "logarithmic",
            "checkpoint": project_root / "runs" / "fno_logarithmic_qat" / "best.ckpt",
            "disable_quant": False,  # Keep fake quant (slower but exact QAT behavior)
        },
        {
            "name": "Freq-Adaptive QAT (no quant)",
            "type": "frequency_adaptive",
            "checkpoint": project_root / "runs" / "fno_frequency_adaptive_qat" / "best.ckpt",
            "disable_quant": True,
        },
        {
            "name": "Mixed Precision QAT (no quant)",
            "type": "mixed_precision",
            "checkpoint": project_root / "runs" / "fno_mixed_precision_qat" / "best.ckpt",
            "disable_quant": True,
        },
    ]

    results = []

    for model_info in models_info:
        name = model_info["name"]
        model_type = model_info["type"]
        checkpoint_path = model_info["checkpoint"]
        disable_quant = model_info.get("disable_quant", False)

        print(f"\n{'-' * 80}")
        print(f"Benchmarking: {name}")
        print(f"{'-' * 80}")

        if not checkpoint_path.exists():
            print(f"⚠ Checkpoint not found: {checkpoint_path}")
            print(f"Skipping {name}...")
            continue

        # Load model
        try:
            if model_type == "fp32":
                model = load_fp32_model(config, checkpoint_path, device)
            else:
                model = load_fft_qat_model(config, checkpoint_path, model_type, device)
                # Optionally disable fake quantization for faster inference
                if disable_quant:
                    disable_quantization(model)
                    print("Fake quantization: DISABLED (fast inference mode)")
                else:
                    print("Fake quantization: ENABLED (QAT simulation mode)")
        except Exception as e:
            print(f"✗ Failed to load model: {e}")
            continue

        model_size_mb = get_model_size_mb(model)
        print(f"Model size: {model_size_mb:.2f} MB")

        # Evaluate accuracy
        print("Evaluating accuracy...")
        try:
            accuracy_metrics = evaluate_accuracy(model, test_loader, criterion, device)
            test_loss = accuracy_metrics["test_loss"]
            print(f"Test loss: {test_loss:.6f}")
        except Exception as e:
            print(f"✗ Accuracy evaluation failed: {e}")
            test_loss = None

        # Benchmark latency
        print("Benchmarking latency...")
        try:
            latency_metrics = benchmark_latency(model, test_loader, device, args.num_iterations)
            avg_latency = latency_metrics["avg_latency_ms"]
            std_latency = latency_metrics["std_latency_ms"]
            throughput = latency_metrics["throughput_samples_per_sec"]
            print(f"Latency: {avg_latency:.2f} ± {std_latency:.2f} ms")
            print(f"Throughput: {throughput:.2f} samples/sec")
        except Exception as e:
            print(f"✗ Latency benchmark failed: {e}")
            avg_latency = None
            std_latency = None
            throughput = None

        results.append({
            "name": name,
            "type": model_type,
            "model_size_mb": model_size_mb,
            "test_loss": test_loss,
            "avg_latency_ms": avg_latency,
            "std_latency_ms": std_latency,
            "throughput": throughput,
        })

    # Print summary
    print(f"\n{'=' * 80}")
    print(f"BENCHMARK SUMMARY")
    print(f"{'=' * 80}\n")

    # Print table header
    print(f"{'Model':<30} {'Size (MB)':<12} {'Test Loss':<12} {'Latency (ms)':<15} {'Throughput':<15}")
    print(f"{'-' * 30} {'-' * 12} {'-' * 12} {'-' * 15} {'-' * 15}")

    # Find baseline for comparison
    baseline = next((r for r in results if r["type"] == "fp32"), None)

    for result in results:
        name = result["name"]
        size = result["model_size_mb"]
        loss = result["test_loss"]
        latency = result["avg_latency_ms"]
        throughput = result["throughput"]

        loss_str = f"{loss:.6f}" if loss is not None else "N/A"
        latency_str = f"{latency:.2f}" if latency is not None else "N/A"
        throughput_str = f"{throughput:.2f}" if throughput is not None else "N/A"

        print(f"{name:<30} {size:<12.2f} {loss_str:<12} {latency_str:<15} {throughput_str:<15}")

    # Print speedup comparison
    if baseline and baseline["avg_latency_ms"] is not None:
        print(f"\n{'-' * 80}")
        print(f"Speedup vs FP32 Baseline:")
        print(f"{'-' * 80}")

        for result in results:
            if result["type"] != "fp32" and result["avg_latency_ms"] is not None:
                speedup = baseline["avg_latency_ms"] / result["avg_latency_ms"]
                accuracy_drop = result["test_loss"] - baseline["test_loss"] if result["test_loss"] and baseline["test_loss"] else None

                print(f"\n{result['name']}:")
                print(f"  Speedup: {speedup:.2f}x")
                if accuracy_drop is not None:
                    print(f"  Test loss change: {accuracy_drop:+.6f}")

    print(f"\n{'=' * 80}\n")


if __name__ == "__main__":
    main()
