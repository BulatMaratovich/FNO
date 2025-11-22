"""Benchmark with TensorRT INT8 on GPU.

This provides REAL INT8 acceleration on NVIDIA GPUs.
Requires: torch-tensorrt (pip install torch-tensorrt)

Note: FFT operations may still run in FP32 as TensorRT doesn't have
native INT8 FFT support. But Conv layers will be truly INT8.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn as nn
from tqdm import tqdm

# Check if torch_tensorrt is available
try:
    import torch_tensorrt
    TENSORRT_AVAILABLE = True
except ImportError:
    TENSORRT_AVAILABLE = False
    print("Warning: torch-tensorrt not installed. Install with:")
    print("  pip install torch-tensorrt")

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


def convert_to_tensorrt(
    model: nn.Module,
    example_input: torch.Tensor,
    example_grid: torch.Tensor,
    precision: str = "fp16",  # "fp32", "fp16", "int8"
    calibration_loader=None,
) -> nn.Module:
    """Convert model to TensorRT for GPU acceleration."""

    if not TENSORRT_AVAILABLE:
        raise RuntimeError("torch-tensorrt not installed")

    print(f"Converting to TensorRT ({precision})...")

    model.eval()

    # Create traced model
    print("  Tracing model...")

    class ModelWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x, grid):
            return self.model(x, grid=grid)

    wrapper = ModelWrapper(model)
    traced = torch.jit.trace(wrapper, (example_input, example_grid))

    # Set precision
    if precision == "fp32":
        enabled_precisions = {torch.float32}
    elif precision == "fp16":
        enabled_precisions = {torch.float16}
    elif precision == "int8":
        enabled_precisions = {torch.int8}
        # Note: INT8 requires calibration data for best accuracy
    else:
        raise ValueError(f"Unknown precision: {precision}")

    print(f"  Compiling with TensorRT (precision: {precision})...")

    # Compile
    trt_model = torch_tensorrt.compile(
        traced,
        inputs=[
            torch_tensorrt.Input(
                min_shape=[1, example_input.shape[1], example_input.shape[2], example_input.shape[3]],
                opt_shape=list(example_input.shape),
                max_shape=[example_input.shape[0] * 2, example_input.shape[1], example_input.shape[2], example_input.shape[3]],
                dtype=torch.float32,
            ),
            torch_tensorrt.Input(
                min_shape=[1, example_grid.shape[1], example_grid.shape[2], example_grid.shape[3]],
                opt_shape=list(example_grid.shape),
                max_shape=[example_grid.shape[0] * 2, example_grid.shape[1], example_grid.shape[2], example_grid.shape[3]],
                dtype=torch.float32,
            ),
        ],
        enabled_precisions=enabled_precisions,
        truncate_long_and_double=True,
    )

    print(f"✓ TensorRT conversion complete!")
    return trt_model


def benchmark_model(
    model: nn.Module,
    dataloader,
    device: torch.device,
    num_iterations: int = 100,
    name: str = "Model",
    is_tensorrt: bool = False,
) -> Dict[str, float]:
    """Benchmark model inference."""
    if not is_tensorrt:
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
            if is_tensorrt:
                _ = model(x, grid)
            else:
                _ = model(x, grid=grid)

    # Benchmark
    times = []
    total_samples = 0

    with torch.no_grad():
        iterator = iter(dataloader)
        for i in tqdm(range(num_iterations), desc=f"  {name}", leave=False):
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
            torch.cuda.synchronize()

            start = time.perf_counter()
            if is_tensorrt:
                _ = model(x, grid)
            else:
                _ = model(x, grid=grid)
            torch.cuda.synchronize()

            end = time.perf_counter()

            times.append(end - start)
            total_samples += batch_size

    times = times[5:] if len(times) > 5 else times
    avg_latency_ms = (sum(times) / len(times)) * 1000
    std_latency_ms = (torch.tensor(times).std().item()) * 1000
    throughput = total_samples / sum(times)

    return {
        "avg_latency_ms": avg_latency_ms,
        "std_latency_ms": std_latency_ms,
        "throughput": throughput,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark TensorRT INT8/FP16 on GPU")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--checkpoint", type=str, default="runs/fno_fp32/best.ckpt")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_iterations", type=int, default=100)

    args = parser.parse_args()

    if not TENSORRT_AVAILABLE:
        print("\n" + "=" * 70)
        print("TensorRT not available!")
        print("=" * 70)
        print("\nTo install torch-tensorrt:")
        print("  pip install torch-tensorrt")
        print("\nAlternatively, use benchmark_real_int8_conv.py for CPU INT8.")
        print("=" * 70 + "\n")
        return

    if not torch.cuda.is_available():
        print("CUDA not available! TensorRT requires GPU.")
        return

    configure_logging()

    project_root = Path(__file__).parent
    config = load_config(str(project_root / args.config))
    config["data"]["batch_size"] = args.batch_size

    set_random_seeds(42, True)

    device = torch.device("cuda")

    print(f"\n{'=' * 70}")
    print(f"TensorRT Benchmark (GPU)")
    print(f"{'=' * 70}")
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Batch size: {args.batch_size}")
    print(f"{'=' * 70}\n")

    # Create dataloaders
    train_loader, _, test_loader, _ = create_dataloaders(config, seed=42)

    # Load FP32 model
    print("Loading FP32 baseline model...")
    model_cfg = config["model"].copy()
    fp32_model = FNO2d(**model_cfg).to(device)

    checkpoint_path = project_root / args.checkpoint
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if "model_state" in state:
            fp32_model.load_state_dict(state["model_state"], strict=False)
        else:
            fp32_model.load_state_dict(state, strict=False)
        print("✓ Loaded checkpoint")

    fp32_model.eval()
    fp32_size = get_model_size_mb(fp32_model)

    # Get example input for TensorRT
    example_batch = next(iter(test_loader))
    example_input = example_batch["x"].to(device)
    example_grid = example_batch.get("grid")
    if example_grid is not None:
        example_grid = example_grid.to(device)
    else:
        # Build default grid
        _, _, h, w = example_input.shape
        xs = torch.linspace(0, 1, w, device=device)
        ys = torch.linspace(0, 1, h, device=device)
        y_grid, x_grid = torch.meshgrid(ys, xs, indexing="ij")
        zeros = torch.zeros_like(x_grid)
        example_grid = torch.stack([zeros, x_grid, y_grid]).unsqueeze(0).repeat(example_input.shape[0], 1, 1, 1)

    results = {}

    # Benchmark FP32 PyTorch
    print(f"\n{'-' * 70}")
    print("1. FP32 PyTorch (baseline)")
    print(f"Model size: {fp32_size:.2f} MB")

    results["FP32 PyTorch"] = benchmark_model(fp32_model, test_loader, device, args.num_iterations, "FP32")
    print(f"Latency: {results['FP32 PyTorch']['avg_latency_ms']:.2f} ms")
    print(f"Throughput: {results['FP32 PyTorch']['throughput']:.2f} samples/sec")

    # Convert to TensorRT FP32
    print(f"\n{'-' * 70}")
    print("2. TensorRT FP32")
    try:
        trt_fp32 = convert_to_tensorrt(fp32_model, example_input, example_grid, "fp32")
        results["TRT FP32"] = benchmark_model(trt_fp32, test_loader, device, args.num_iterations, "TRT-FP32", is_tensorrt=True)
        print(f"Latency: {results['TRT FP32']['avg_latency_ms']:.2f} ms")
        print(f"Throughput: {results['TRT FP32']['throughput']:.2f} samples/sec")
    except Exception as e:
        print(f"✗ Failed: {e}")
        results["TRT FP32"] = None

    # Convert to TensorRT FP16
    print(f"\n{'-' * 70}")
    print("3. TensorRT FP16 (half precision)")
    try:
        trt_fp16 = convert_to_tensorrt(fp32_model, example_input, example_grid, "fp16")
        results["TRT FP16"] = benchmark_model(trt_fp16, test_loader, device, args.num_iterations, "TRT-FP16", is_tensorrt=True)
        print(f"Latency: {results['TRT FP16']['avg_latency_ms']:.2f} ms")
        print(f"Throughput: {results['TRT FP16']['throughput']:.2f} samples/sec")
    except Exception as e:
        print(f"✗ Failed: {e}")
        results["TRT FP16"] = None

    # Convert to TensorRT INT8
    print(f"\n{'-' * 70}")
    print("4. TensorRT INT8")
    try:
        trt_int8 = convert_to_tensorrt(fp32_model, example_input, example_grid, "int8", train_loader)
        results["TRT INT8"] = benchmark_model(trt_int8, test_loader, device, args.num_iterations, "TRT-INT8", is_tensorrt=True)
        print(f"Latency: {results['TRT INT8']['avg_latency_ms']:.2f} ms")
        print(f"Throughput: {results['TRT INT8']['throughput']:.2f} samples/sec")
    except Exception as e:
        print(f"✗ Failed: {e}")
        print(f"  Note: INT8 may fail if FFT ops can't be quantized")
        results["TRT INT8"] = None

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")

    baseline = results["FP32 PyTorch"]["avg_latency_ms"]

    print(f"\n{'Model':<25} {'Latency (ms)':<15} {'Speedup':<15} {'Throughput':<15}")
    print(f"{'-' * 25} {'-' * 15} {'-' * 15} {'-' * 15}")

    for name, metrics in results.items():
        if metrics is not None:
            latency = metrics["avg_latency_ms"]
            speedup = baseline / latency
            throughput = metrics["throughput"]
            print(f"{name:<25} {latency:<15.2f} {speedup:<15.2f}x {throughput:<15.2f}")
        else:
            print(f"{name:<25} {'FAILED':<15} {'-':<15} {'-':<15}")

    print(f"\n{'=' * 70}")
    print("Notes:")
    print("- TensorRT provides real hardware acceleration on NVIDIA GPUs")
    print("- FP16 usually gives 2x speedup with minimal accuracy loss")
    print("- INT8 may fail for FFT operations (not supported in INT8)")
    print("- For best INT8 results, use QAT-trained model weights")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
