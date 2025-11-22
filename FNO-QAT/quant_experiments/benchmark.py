"""Benchmark inference performance of FP32 vs quantized models."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
from tqdm import tqdm

from .data import create_dataloaders
from .models import FNO2d
from .quant import AdaRoundQuantStrategy, LSQQuantStrategy, PACTQuantStrategy
from .utils import configure_logging, load_config, set_random_seeds


def get_model_size_mb(model: nn.Module) -> float:
    """Calculate model size in MB."""
    param_size = 0
    buffer_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    size_mb = (param_size + buffer_size) / 1024**2
    return size_mb


def warmup_model(model: nn.Module, dataloader, device: torch.device, num_warmup: int = 10) -> None:
    """Warmup model with a few forward passes."""
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= num_warmup:
                break
            x = batch["x"].to(device)
            grid = batch.get("grid")
            if grid is not None:
                grid = grid.to(device)
            _ = model(x, grid=grid)


def benchmark_inference(
    model: nn.Module,
    dataloader,
    device: torch.device,
    num_iterations: int = 100,
) -> Dict[str, float]:
    """Benchmark model inference performance."""
    model.eval()
    model.to(device)

    # Warmup
    print(f"  Warming up ({10} iterations)...")
    warmup_model(model, dataloader, device, num_warmup=10)

    # Benchmark
    print(f"  Benchmarking ({num_iterations} iterations)...")
    times = []
    total_samples = 0

    with torch.no_grad():
        iterator = iter(dataloader)
        for i in tqdm(range(num_iterations), desc="  Inference", leave=False):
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

            # Synchronize before timing
            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()
            _ = model(x, grid=grid)

            # Synchronize after forward pass
            if device.type == "cuda":
                torch.cuda.synchronize()

            end = time.perf_counter()

            times.append(end - start)
            total_samples += batch_size

    # Calculate statistics
    times = times[10:]  # Skip first 10 for stability
    avg_latency_ms = (sum(times) / len(times)) * 1000
    std_latency_ms = (torch.tensor(times).std().item()) * 1000
    throughput = total_samples / sum(times)

    return {
        "avg_latency_ms": avg_latency_ms,
        "std_latency_ms": std_latency_ms,
        "throughput_samples_per_sec": throughput,
    }


def load_model_from_checkpoint(config: Dict[str, Any], checkpoint_path: str, device: torch.device) -> nn.Module:
    """Load FP32 model from checkpoint."""
    model_cfg = config["model"].copy()
    model = FNO2d(**model_cfg).to(device)

    if Path(checkpoint_path).exists():
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state["model_state"], strict=False)
        print(f"Loaded checkpoint from {checkpoint_path}")
    else:
        print(f"Warning: checkpoint not found at {checkpoint_path}")

    return model


def build_quantized_model(
    config: Dict[str, Any],
    checkpoint_path: str,
    device: torch.device,
    calibrate_loader=None,
) -> nn.Module:
    """Build and calibrate quantized model."""
    # Load FP32 model first
    fp32_model = load_model_from_checkpoint(config, checkpoint_path, device)

    # Apply quantization strategy
    quant_config = config["quantization"].copy()
    method = quant_config.get("method", "adaround")

    if method == "adaround":
        strategy = AdaRoundQuantStrategy(quant_config)
    elif method == "lsq":
        strategy = LSQQuantStrategy(quant_config)
    elif method == "pact":
        strategy = PACTQuantStrategy(quant_config)
    else:
        raise ValueError(f"Unsupported quantization method: {method}")

    # Attach strategy
    quant_model = strategy.attach(fp32_model)

    # Calibrate if needed
    if calibrate_loader is not None and hasattr(strategy, "calibrate"):
        print(f"Calibrating {method.upper()} model...")
        strategy.calibrate(calibrate_loader)

    return quant_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FNO inference performance.")
    parser.add_argument("--fp32_config", type=str, required=True, help="Path to FP32 config file")
    parser.add_argument("--quant_config", type=str, required=True, help="Path to quantized config file")
    parser.add_argument("--fp32_checkpoint", type=str, required=True, help="Path to FP32 checkpoint")
    parser.add_argument("--num_iterations", type=int, default=100, help="Number of benchmark iterations")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for benchmarking")
    args = parser.parse_args()

    configure_logging()

    # Load configs
    fp32_config = load_config(args.fp32_config)
    quant_config = load_config(args.quant_config)

    # Override batch size if specified
    if args.batch_size:
        fp32_config["data"]["batch_size"] = args.batch_size
        quant_config["data"]["batch_size"] = args.batch_size

    set_random_seeds(42, True)

    device = torch.device(fp32_config["experiment"].get("device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    print(f"Device: {device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Iterations: {args.num_iterations}")
    print()

    # Create dataloaders
    _, _, test_loader, _ = create_dataloaders(fp32_config, seed=42)

    # Benchmark FP32 model
    print("=" * 60)
    print("FP32 Model Benchmark")
    print("=" * 60)
    fp32_model = load_model_from_checkpoint(fp32_config, args.fp32_checkpoint, device)
    fp32_size = get_model_size_mb(fp32_model)
    print(f"Model size: {fp32_size:.2f} MB")

    fp32_results = benchmark_inference(fp32_model, test_loader, device, args.num_iterations)
    print(f"Results:")
    print(f"  Latency: {fp32_results['avg_latency_ms']:.2f} ± {fp32_results['std_latency_ms']:.2f} ms")
    print(f"  Throughput: {fp32_results['throughput_samples_per_sec']:.2f} samples/sec")
    print()

    # Benchmark Quantized model
    print("=" * 60)
    print("Quantized Model Benchmark")
    print("=" * 60)

    # Create calibration loader
    calibrate_steps = quant_config.get("quantization", {}).get("calibrate_steps", 100)
    calib_config = quant_config.copy()
    calib_config["data"]["batch_size"] = 4
    calib_loader, _, _, _ = create_dataloaders(calib_config, seed=42)

    quant_model = build_quantized_model(quant_config, args.fp32_checkpoint, device, calib_loader)
    quant_size = get_model_size_mb(quant_model)
    print(f"Model size: {quant_size:.2f} MB")

    quant_results = benchmark_inference(quant_model, test_loader, device, args.num_iterations)
    print(f"Results:")
    print(f"  Latency: {quant_results['avg_latency_ms']:.2f} ± {quant_results['std_latency_ms']:.2f} ms")
    print(f"  Throughput: {quant_results['throughput_samples_per_sec']:.2f} samples/sec")
    print()

    # Comparison
    print("=" * 60)
    print("Comparison (FP32 vs Quantized)")
    print("=" * 60)
    print(f"Model size reduction: {fp32_size / quant_size:.2f}x")
    print(f"Latency speedup: {fp32_results['avg_latency_ms'] / quant_results['avg_latency_ms']:.2f}x")
    print(f"Throughput improvement: {quant_results['throughput_samples_per_sec'] / fp32_results['throughput_samples_per_sec']:.2f}x")
    print()


if __name__ == "__main__":
    main()
