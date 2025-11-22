"""Benchmark custom INT8 implementation with hybrid quantization."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn
from tqdm import tqdm

from quant_experiments.data import create_dataloaders
from quant_experiments.models import FNO2d
from quant_experiments.models_int8 import HybridQuantizedFNO2d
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


def load_model_from_checkpoint(
    config: Dict[str, Any],
    checkpoint_path: str,
    device: torch.device
) -> nn.Module:
    """Load FP32 model from checkpoint."""
    model_cfg = config["model"].copy()
    model = FNO2d(**model_cfg).to(device)

    if Path(checkpoint_path).exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)

        if "model_state" in state:
            model.load_state_dict(state["model_state"], strict=False)
        elif "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"], strict=False)
        elif "state_dict" in state:
            model.load_state_dict(state["state_dict"], strict=False)
        else:
            model.load_state_dict(state, strict=False)

        print(f"✓ Loaded checkpoint")
    else:
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    return model


def collect_calibration_data(
    dataloader,
    num_samples: int = 100
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Collect calibration data for quantization."""
    calibration_data = []

    for i, batch in enumerate(dataloader):
        if i >= num_samples:
            break

        x = batch["x"].cpu()
        grid = batch.get("grid")
        if grid is not None:
            grid = grid.cpu()

        calibration_data.append((x, grid))

    return calibration_data


def benchmark_model(
    model: nn.Module,
    dataloader,
    device: torch.device,
    num_iterations: int = 50,
    model_name: str = "Model",
) -> Dict[str, float]:
    """Benchmark model inference."""
    model.eval()
    model = model.to(device)

    # Warmup
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= 5:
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
        for i in tqdm(range(num_iterations), desc=f"  {model_name}", leave=False):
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
    parser = argparse.ArgumentParser(
        description="Benchmark custom INT8 implementation"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="runs/fno_fp32/best.ckpt",
        help="Path to FP32 checkpoint"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--num_iterations",
        type=int,
        default=50,
        help="Number of benchmark iterations"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size"
    )
    parser.add_argument(
        "--calibration_samples",
        type=int,
        default=100,
        help="Number of samples for calibration"
    )
    parser.add_argument(
        "--use_cuda",
        action="store_true",
        help="Use CUDA if available"
    )

    args = parser.parse_args()

    configure_logging()

    # Setup paths
    project_root = Path(__file__).parent
    checkpoint_path = project_root / args.checkpoint
    config_path = project_root / args.config

    # Load config
    config = load_config(str(config_path))
    config["data"]["batch_size"] = args.batch_size

    set_random_seeds(42, True)

    device = torch.device("cuda" if args.use_cuda and torch.cuda.is_available() else "cpu")

    print(f"\n{'=' * 80}")
    print(f"Custom INT8 Kernel Benchmark")
    print(f"{'=' * 80}")
    print(f"Device: {device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Iterations: {args.num_iterations}")
    print(f"Calibration samples: {args.calibration_samples}")
    print(f"\nHybrid quantization: INT8 Conv2d + FP32 Spectral layers")
    print(f"{'=' * 80}\n")

    # Create dataloaders
    train_loader, _, test_loader, _ = create_dataloaders(config, seed=42)

    # ========================================================================
    # 1. Load and benchmark FP32 model
    # ========================================================================
    print(f"\n{'-' * 80}")
    print(f"1. FP32 Baseline Model")
    print(f"{'-' * 80}")

    fp32_model = load_model_from_checkpoint(config, str(checkpoint_path), device)
    fp32_size = get_model_size_mb(fp32_model)
    print(f"Model size: {fp32_size:.2f} MB")

    fp32_results = benchmark_model(
        fp32_model, test_loader, device, args.num_iterations, "FP32"
    )

    print(f"Results:")
    print(f"  Latency: {fp32_results['avg_latency_ms']:.2f} ± {fp32_results['std_latency_ms']:.2f} ms")
    print(f"  Throughput: {fp32_results['throughput_samples_per_sec']:.2f} samples/sec")

    # ========================================================================
    # 2. Convert to hybrid quantized model
    # ========================================================================
    print(f"\n{'-' * 80}")
    print(f"2. Converting to Hybrid INT8 Model")
    print(f"{'-' * 80}")

    # Collect calibration data
    print(f"Collecting calibration data ({args.calibration_samples} samples)...")
    calibration_data = collect_calibration_data(train_loader, args.calibration_samples)

    # Convert to quantized model
    print("Converting FP32 → Hybrid INT8...")
    fp32_model_cpu = load_model_from_checkpoint(config, str(checkpoint_path), torch.device("cpu"))

    int8_model = HybridQuantizedFNO2d.from_float_model(
        fp32_model_cpu,
        calibration_data=calibration_data
    )

    int8_model = int8_model.to(device)
    int8_size = get_model_size_mb(int8_model)

    print(f"\nModel sizes:")
    print(f"  FP32: {fp32_size:.2f} MB")
    print(f"  INT8 (hybrid): {int8_size:.2f} MB")
    print(f"  Compression: {fp32_size / int8_size:.2f}x")

    # ========================================================================
    # 3. Benchmark INT8 model
    # ========================================================================
    print(f"\n{'-' * 80}")
    print(f"3. Benchmarking Hybrid INT8 Model")
    print(f"{'-' * 80}")

    int8_results = benchmark_model(
        int8_model, test_loader, device, args.num_iterations, "INT8"
    )

    print(f"Results:")
    print(f"  Latency: {int8_results['avg_latency_ms']:.2f} ± {int8_results['std_latency_ms']:.2f} ms")
    print(f"  Throughput: {int8_results['throughput_samples_per_sec']:.2f} samples/sec")

    # ========================================================================
    # 4. Summary
    # ========================================================================
    print(f"\n{'=' * 80}")
    print(f"BENCHMARK SUMMARY")
    print(f"{'=' * 80}\n")

    speedup = fp32_results['avg_latency_ms'] / int8_results['avg_latency_ms']
    throughput_gain = int8_results['throughput_samples_per_sec'] / fp32_results['throughput_samples_per_sec']

    print(f"{'Metric':<30} {'FP32':<20} {'INT8 (Hybrid)':<20} {'Improvement':<15}")
    print(f"{'-'*30} {'-'*20} {'-'*20} {'-'*15}")
    print(f"{'Model Size (MB)':<30} {fp32_size:<20.2f} {int8_size:<20.2f} {fp32_size/int8_size:<15.2f}x")
    print(f"{'Latency (ms)':<30} {fp32_results['avg_latency_ms']:<20.2f} {int8_results['avg_latency_ms']:<20.2f} {speedup:<15.2f}x")
    print(f"{'Throughput (samples/s)':<30} {fp32_results['throughput_samples_per_sec']:<20.2f} {int8_results['throughput_samples_per_sec']:<20.2f} {throughput_gain:<15.2f}x")

    print(f"\n{'-' * 80}")
    print(f"\nINTERPRETATION:")
    if speedup > 1.1:
        print(f"✓ INT8 model is {speedup:.2f}x faster than FP32!")
        print(f"  - Conv2d layers quantized to INT8")
        print(f"  - Spectral layers kept in FP32 for accuracy")
        print(f"  - Model size reduced by {fp32_size/int8_size:.2f}x")
    elif speedup > 0.9:
        print(f"→ INT8 model has similar performance to FP32 ({speedup:.2f}x)")
        print(f"  - Minor overhead from quantization/dequantization")
        print(f"  - Model size still reduced by {fp32_size/int8_size:.2f}x")
    else:
        print(f"✗ INT8 model is slower than FP32 ({1/speedup:.2f}x slower)")
        print(f"  - Possible reasons:")
        print(f"    • Dequantization overhead")
        print(f"    • Small batch size doesn't benefit from INT8")
        print(f"    • CPU optimized INT8 ops not fully utilized")

    print(f"\nNOTE:")
    print(f"  • Spectral layers (FFT) kept in FP32 - can't be quantized")
    print(f"  • Conv2d layers: lift, {fp32_model.n_layers}x pointwise, projection → INT8")
    print(f"  • For better speedup: use larger batch sizes or GPU with TensorRT")
    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    main()
