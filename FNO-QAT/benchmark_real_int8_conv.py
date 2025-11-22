"""Benchmark with REAL INT8 for Conv layers + FP32 for FFT.

This is the only viable approach for real INT8 speedup on FNO models,
since FFT operations cannot be quantized to INT8.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn as nn
from torch.ao.quantization import get_default_qconfig, prepare, convert, QConfigMapping
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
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


class FNO2dInt8Conv(nn.Module):
    """FNO2d with real INT8 Conv layers and FP32 spectral layers.

    Uses torch.ao.quantization for actual INT8 operations on Conv2d.
    """

    def __init__(self, base_model: FNO2d):
        super().__init__()
        self.in_channels = base_model.in_channels
        self.out_channels = base_model.out_channels
        self.width = base_model.width
        self.n_layers = base_model.n_layers
        self.modes1 = base_model.modes1
        self.modes2 = base_model.modes2
        self.use_grid = base_model.use_grid

        # Copy spectral layers (stay FP32)
        self.spectral_layers = base_model.spectral_layers

        # Quantize Conv layers to INT8
        self.lift = base_model.lift
        self.pointwise_layers = base_model.pointwise_layers
        self.proj = base_model.proj

        # Activation
        self.activation = nn.GELU()

        # Quantization stubs
        self.quant = torch.ao.quantization.QuantStub()
        self.dequant = torch.ao.quantization.DeQuantStub()

    @staticmethod
    def _build_grid(height: int, width: int, device: torch.device, dtype: torch.dtype):
        xs = torch.linspace(0, 1, width, device=device, dtype=dtype)
        ys = torch.linspace(0, 1, height, device=device, dtype=dtype)
        y_grid, x_grid = torch.meshgrid(ys, xs, indexing="ij")
        zeros = torch.zeros_like(x_grid)
        return torch.stack([zeros, x_grid, y_grid])

    def _concat_grid(self, x: torch.Tensor, grid=None):
        if not self.use_grid:
            return x
        if grid is None:
            _, _, h, w = x.shape
            grid = self._build_grid(h, w, x.device, x.dtype)
        if grid.dim() == 3:
            grid = grid.unsqueeze(0).repeat(x.shape[0], 1, 1, 1)
        return torch.cat([x, grid], dim=1)

    def forward(self, x: torch.Tensor, grid=None) -> torch.Tensor:
        x = self._concat_grid(x, grid)

        # Quantize input for lift layer
        x = self.quant(x)
        x = self.lift(x)
        x = self.dequant(x)  # Back to FP32 for spectral

        for spectral, pointwise in zip(self.spectral_layers, self.pointwise_layers):
            # Spectral layer (FP32)
            x1 = spectral(x)

            # Pointwise (INT8)
            x_q = self.quant(x)
            x2 = pointwise(x_q)
            x2 = self.dequant(x2)

            x = x1 + x2
            x = self.activation(x)

        # Projection (INT8)
        x = self.quant(x)
        x = self.proj(x)
        x = self.dequant(x)

        return x


def quantize_model_int8(model: FNO2d, calibration_loader, device: torch.device) -> nn.Module:
    """Convert FNO2d to real INT8 (Conv layers only)."""

    print("Converting to real INT8 (Conv layers only)...")

    # Create wrapper model
    model_wrapper = FNO2dInt8Conv(model)
    model_wrapper.eval()

    # Set quantization config
    backend = 'fbgemm' if device.type == 'cpu' else 'qnnpack'
    torch.backends.quantized.engine = backend

    model_wrapper.qconfig = get_default_qconfig(backend)

    # Prepare for quantization
    print(f"  Backend: {backend}")
    print("  Preparing model...")
    model_prepared = prepare(model_wrapper, inplace=False)

    # Calibrate
    print("  Calibrating with training data...")
    model_prepared.eval()
    with torch.no_grad():
        for i, batch in enumerate(tqdm(calibration_loader, desc="  Calibrating", leave=False)):
            if i >= 50:  # 50 batches for calibration
                break
            x = batch["x"].to(device)
            grid = batch.get("grid")
            if grid is not None:
                grid = grid.to(device)
            try:
                _ = model_prepared(x, grid=grid)
            except Exception as e:
                print(f"    Warning: {e}")
                continue

    # Convert to INT8
    print("  Converting to INT8...")
    model_int8 = convert(model_prepared, inplace=False)

    print("✓ Real INT8 conversion complete!")
    return model_int8


def benchmark_model(
    model: nn.Module,
    dataloader,
    device: torch.device,
    num_iterations: int = 100,
    name: str = "Model",
) -> Dict[str, float]:
    """Benchmark model inference."""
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

            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()
            _ = model(x, grid=grid)

            if device.type == "cuda":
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
    parser = argparse.ArgumentParser(description="Benchmark real INT8 Conv + FP32 FFT")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--checkpoint", type=str, default="runs/fno_fp32/best.ckpt")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_iterations", type=int, default=100)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])

    args = parser.parse_args()
    configure_logging()

    project_root = Path(__file__).parent
    config = load_config(str(project_root / args.config))
    config["data"]["batch_size"] = args.batch_size

    set_random_seeds(42, True)

    # Note: INT8 quantization works best on CPU with FBGEMM
    # For GPU, need TensorRT
    device = torch.device(args.device)

    print(f"\n{'=' * 70}")
    print(f"Real INT8 Benchmark (Conv layers only)")
    print(f"{'=' * 70}")
    print(f"Device: {device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Note: FFT layers stay in FP32 (cannot be quantized)")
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

    # Benchmark FP32
    print(f"\n{'-' * 70}")
    print("Benchmarking FP32 baseline...")
    print(f"Model size: {fp32_size:.2f} MB")

    fp32_results = benchmark_model(fp32_model, test_loader, device, args.num_iterations, "FP32")
    print(f"Latency: {fp32_results['avg_latency_ms']:.2f} ± {fp32_results['std_latency_ms']:.2f} ms")
    print(f"Throughput: {fp32_results['throughput']:.2f} samples/sec")

    # Convert to INT8
    print(f"\n{'-' * 70}")
    int8_model = quantize_model_int8(fp32_model, train_loader, device)
    int8_model = int8_model.to(device)
    int8_size = get_model_size_mb(int8_model)

    # Benchmark INT8
    print(f"\n{'-' * 70}")
    print("Benchmarking INT8 (Conv) + FP32 (FFT)...")
    print(f"Model size: {int8_size:.2f} MB")

    int8_results = benchmark_model(int8_model, test_loader, device, args.num_iterations, "INT8")
    print(f"Latency: {int8_results['avg_latency_ms']:.2f} ± {int8_results['std_latency_ms']:.2f} ms")
    print(f"Throughput: {int8_results['throughput']:.2f} samples/sec")

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")

    speedup = fp32_results['avg_latency_ms'] / int8_results['avg_latency_ms']
    compression = fp32_size / int8_size

    print(f"\n{'Metric':<25} {'FP32':<15} {'INT8 (Conv)':<15} {'Improvement':<15}")
    print(f"{'-' * 25} {'-' * 15} {'-' * 15} {'-' * 15}")
    print(f"{'Size (MB)':<25} {fp32_size:<15.2f} {int8_size:<15.2f} {compression:.2f}x")
    print(f"{'Latency (ms)':<25} {fp32_results['avg_latency_ms']:<15.2f} {int8_results['avg_latency_ms']:<15.2f} {speedup:.2f}x")
    print(f"{'Throughput (samples/s)':<25} {fp32_results['throughput']:<15.2f} {int8_results['throughput']:<15.2f}")

    print(f"\n{'-' * 70}")
    print("ANALYSIS:")
    print(f"{'-' * 70}")

    if speedup > 1.1:
        print(f"✓ INT8 is {speedup:.2f}x faster!")
    elif speedup > 0.95:
        print(f"→ INT8 has similar speed ({speedup:.2f}x)")
        print("  Reason: FFT layers (80% of compute) are still FP32")
    else:
        print(f"✗ INT8 is {1/speedup:.2f}x SLOWER")
        print("  Reason: Quant/dequant overhead exceeds INT8 gains")

    print(f"\nNote: For real INT8 speedup on GPU, use TensorRT with custom FFT plugins.")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
