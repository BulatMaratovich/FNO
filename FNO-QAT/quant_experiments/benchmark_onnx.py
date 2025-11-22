"""Benchmark inference performance: FP32 PyTorch vs INT8 ONNX Runtime."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from .data import create_dataloaders
from .models import FNO2d
from .quant import AdaRoundQuantStrategy
from .utils import configure_logging, load_config, set_random_seeds

try:
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_dynamic, quantize_static
    from onnxruntime.quantization.calibrate import CalibrationDataReader

    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("Warning: onnxruntime not available. Install with: pip install onnx onnxruntime")


class FNOCalibrationDataReader(CalibrationDataReader):
    """Calibration data reader for ONNX quantization."""

    def __init__(self, dataloader, num_samples: int = 100, use_grid: bool = True):
        self.dataloader = dataloader
        self.num_samples = num_samples
        self.use_grid = use_grid
        self.iterator = iter(dataloader)
        self.count = 0
        self.input_name = "input"
        self.grid_name = "grid"

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        if self.count >= self.num_samples:
            return None

        try:
            batch = next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.dataloader)
            batch = next(self.iterator)

        x = batch["x"].cpu().numpy()
        inputs = {self.input_name: x}

        if self.use_grid:
            grid = batch.get("grid")
            if grid is not None:
                inputs[self.grid_name] = grid.cpu().numpy()

        self.count += 1
        return inputs

    def rewind(self):
        self.iterator = iter(self.dataloader)
        self.count = 0


def get_model_size_mb(model: nn.Module) -> float:
    """Calculate PyTorch model size in MB."""
    param_size = 0
    buffer_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    size_mb = (param_size + buffer_size) / 1024**2
    return size_mb


def get_onnx_model_size_mb(onnx_path: str) -> float:
    """Calculate ONNX model file size in MB."""
    size_bytes = Path(onnx_path).stat().st_size
    return size_bytes / 1024**2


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


def export_to_onnx(
    model: nn.Module,
    output_path: str,
    input_shape: Tuple[int, ...],
    use_grid: bool = True,
    opset_version: int = 18,
) -> None:
    """Export PyTorch model to ONNX format."""
    model.eval()
    device = next(model.parameters()).device

    # Create dummy inputs
    dummy_x = torch.randn(input_shape, device=device)

    if use_grid:
        # Grid shape: [batch, 3, height, width]
        grid_shape = (input_shape[0], 3, input_shape[2], input_shape[3])
        dummy_grid = torch.randn(grid_shape, device=device)
        dummy_inputs = (dummy_x, dummy_grid)
        input_names = ["input", "grid"]
        dynamic_axes = {
            "input": {0: "batch_size"},
            "grid": {0: "batch_size"},
            "output": {0: "batch_size"},
        }
    else:
        dummy_inputs = (dummy_x,)
        input_names = ["input"]
        dynamic_axes = {
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        }

    output_names = ["output"]

    print(f"Exporting to ONNX: {output_path}")
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_inputs,
            output_path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            do_constant_folding=True,
            verbose=False,
        )
    print(f"ONNX export completed: {output_path}")


def quantize_onnx_model(
    onnx_fp32_path: str,
    onnx_int8_path: str,
    calibration_reader: Optional[CalibrationDataReader] = None,
    quantization_mode: str = "dynamic",
) -> None:
    """Quantize ONNX model to INT8."""
    print(f"Quantizing ONNX model ({quantization_mode} quantization)...")

    if quantization_mode == "dynamic":
        quantize_dynamic(
            model_input=onnx_fp32_path,
            model_output=onnx_int8_path,
            weight_type=QuantType.QInt8,
            optimize_model=True,
        )
    elif quantization_mode == "static":
        if calibration_reader is None:
            raise ValueError("Static quantization requires calibration_reader")

        quantize_static(
            model_input=onnx_fp32_path,
            model_output=onnx_int8_path,
            calibration_data_reader=calibration_reader,
            quant_format=QuantFormat.QDQ,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QUInt8,
            optimize_model=True,
        )
    else:
        raise ValueError(f"Unknown quantization mode: {quantization_mode}")

    print(f"ONNX quantization completed: {onnx_int8_path}")


def benchmark_pytorch_model(
    model: nn.Module,
    dataloader,
    device: torch.device,
    num_iterations: int = 100,
    use_grid: bool = True,
) -> Dict[str, float]:
    """Benchmark PyTorch model inference."""
    model.eval()
    model.to(device)

    times = []
    total_samples = 0

    # Warmup
    print(f"  Warming up...")
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= 10:
                break
            x = batch["x"].to(device)
            grid = batch.get("grid")
            if grid is not None and use_grid:
                grid = grid.to(device)
                _ = model(x, grid=grid)
            else:
                _ = model(x, grid=None)

    # Benchmark
    print(f"  Benchmarking ({num_iterations} iterations)...")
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
            if grid is not None and use_grid:
                grid = grid.to(device)

            batch_size = x.shape[0]

            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()

            if use_grid and grid is not None:
                _ = model(x, grid=grid)
            else:
                _ = model(x, grid=None)

            if device.type == "cuda":
                torch.cuda.synchronize()

            end = time.perf_counter()

            times.append(end - start)
            total_samples += batch_size

    times = times[10:]  # Skip first 10
    avg_latency_ms = (sum(times) / len(times)) * 1000
    std_latency_ms = (np.std(times)) * 1000
    throughput = total_samples / sum(times)

    return {
        "avg_latency_ms": avg_latency_ms,
        "std_latency_ms": std_latency_ms,
        "throughput_samples_per_sec": throughput,
    }


def benchmark_onnx_model(
    onnx_path: str,
    dataloader,
    num_iterations: int = 100,
    use_grid: bool = True,
    providers: Optional[list] = None,
) -> Dict[str, float]:
    """Benchmark ONNX Runtime model inference."""
    if providers is None:
        providers = ["CPUExecutionProvider"]

    print(f"  Loading ONNX model: {onnx_path}")
    print(f"  Providers: {providers}")

    session = ort.InferenceSession(onnx_path, providers=providers)

    input_names = [inp.name for inp in session.get_inputs()]
    output_names = [out.name for out in session.get_outputs()]

    print(f"  Input names: {input_names}")
    print(f"  Output names: {output_names}")

    times = []
    total_samples = 0

    # Warmup
    print(f"  Warming up...")
    for i, batch in enumerate(dataloader):
        if i >= 10:
            break
        x = batch["x"].cpu().numpy()
        inputs = {input_names[0]: x}

        if use_grid and len(input_names) > 1:
            grid = batch.get("grid")
            if grid is not None:
                inputs[input_names[1]] = grid.cpu().numpy()

        _ = session.run(output_names, inputs)

    # Benchmark
    print(f"  Benchmarking ({num_iterations} iterations)...")
    iterator = iter(dataloader)
    for i in tqdm(range(num_iterations), desc="  Inference", leave=False):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(dataloader)
            batch = next(iterator)

        x = batch["x"].cpu().numpy()
        inputs = {input_names[0]: x}

        if use_grid and len(input_names) > 1:
            grid = batch.get("grid")
            if grid is not None:
                inputs[input_names[1]] = grid.cpu().numpy()

        batch_size = x.shape[0]

        start = time.perf_counter()
        _ = session.run(output_names, inputs)
        end = time.perf_counter()

        times.append(end - start)
        total_samples += batch_size

    times = times[10:]  # Skip first 10
    avg_latency_ms = (sum(times) / len(times)) * 1000
    std_latency_ms = (np.std(times)) * 1000
    throughput = total_samples / sum(times)

    return {
        "avg_latency_ms": avg_latency_ms,
        "std_latency_ms": std_latency_ms,
        "throughput_samples_per_sec": throughput,
    }


def main() -> None:
    if not ONNX_AVAILABLE:
        print("Error: ONNX Runtime not available. Install with: pip install onnx onnxruntime")
        return

    parser = argparse.ArgumentParser(description="Benchmark FNO inference: PyTorch vs ONNX.")
    parser.add_argument("--fp32_config", type=str, required=True, help="Path to FP32 config")
    parser.add_argument("--quant_config", type=str, required=True, help="Path to quantized config")
    parser.add_argument("--fp32_checkpoint", type=str, required=True, help="Path to FP32 checkpoint")
    parser.add_argument("--num_iterations", type=int, default=100, help="Benchmark iterations")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--output_dir", type=str, default="onnx_models", help="Output directory for ONNX models")
    parser.add_argument("--quantization_mode", type=str, default="dynamic", choices=["dynamic", "static"],
                        help="ONNX quantization mode")
    parser.add_argument("--use_cuda", action="store_true", help="Use CUDA for PyTorch benchmark")
    args = parser.parse_args()

    configure_logging()

    fp32_config = load_config(args.fp32_config)
    quant_config = load_config(args.quant_config)

    if args.batch_size:
        fp32_config["data"]["batch_size"] = args.batch_size
        quant_config["data"]["batch_size"] = args.batch_size

    set_random_seeds(42, True)

    device = torch.device("cuda" if args.use_cuda and torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Iterations: {args.num_iterations}")
    print(f"Output directory: {args.output_dir}")
    print()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    # Create dataloaders
    train_loader, _, test_loader, _ = create_dataloaders(fp32_config, seed=42)
    use_grid = fp32_config["model"].get("use_grid", True)

    # Get input shape from first batch
    sample_batch = next(iter(test_loader))
    input_shape = tuple(sample_batch["x"].shape)

    # ============================================================
    # 1. FP32 PyTorch Benchmark
    # ============================================================
    print("=" * 60)
    print("FP32 PyTorch Model Benchmark")
    print("=" * 60)
    fp32_model = load_model_from_checkpoint(fp32_config, args.fp32_checkpoint, device)
    fp32_size = get_model_size_mb(fp32_model)
    print(f"Model size: {fp32_size:.2f} MB")

    fp32_results = benchmark_pytorch_model(fp32_model, test_loader, device, args.num_iterations, use_grid)
    print(f"Results:")
    print(f"  Latency: {fp32_results['avg_latency_ms']:.2f} ± {fp32_results['std_latency_ms']:.2f} ms")
    print(f"  Throughput: {fp32_results['throughput_samples_per_sec']:.2f} samples/sec")
    print()

    # ============================================================
    # 2. Export FP32 to ONNX
    # ============================================================
    print("=" * 60)
    print("Exporting FP32 Model to ONNX")
    print("=" * 60)

    fp32_model_cpu = load_model_from_checkpoint(fp32_config, args.fp32_checkpoint, torch.device("cpu"))
    fp32_onnx_path = str(output_dir / "fno_fp32.onnx")
    export_to_onnx(fp32_model_cpu, fp32_onnx_path, input_shape, use_grid=use_grid)
    fp32_onnx_size = get_onnx_model_size_mb(fp32_onnx_path)
    print(f"FP32 ONNX model size: {fp32_onnx_size:.2f} MB")
    print()

    # ============================================================
    # 3. Quantize ONNX to INT8
    # ============================================================
    print("=" * 60)
    print("Quantizing ONNX Model to INT8")
    print("=" * 60)

    int8_onnx_path = str(output_dir / "fno_int8.onnx")

    if args.quantization_mode == "static":
        calibration_reader = FNOCalibrationDataReader(train_loader, num_samples=100, use_grid=use_grid)
        quantize_onnx_model(fp32_onnx_path, int8_onnx_path, calibration_reader, "static")
    else:
        quantize_onnx_model(fp32_onnx_path, int8_onnx_path, quantization_mode="dynamic")

    int8_onnx_size = get_onnx_model_size_mb(int8_onnx_path)
    print(f"INT8 ONNX model size: {int8_onnx_size:.2f} MB")
    print()

    # ============================================================
    # 4. Benchmark FP32 ONNX Runtime
    # ============================================================
    print("=" * 60)
    print("FP32 ONNX Runtime Benchmark")
    print("=" * 60)

    onnx_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.use_cuda else ["CPUExecutionProvider"]
    fp32_onnx_results = benchmark_onnx_model(fp32_onnx_path, test_loader, args.num_iterations, use_grid, onnx_providers)

    print(f"Results:")
    print(f"  Latency: {fp32_onnx_results['avg_latency_ms']:.2f} ± {fp32_onnx_results['std_latency_ms']:.2f} ms")
    print(f"  Throughput: {fp32_onnx_results['throughput_samples_per_sec']:.2f} samples/sec")
    print()

    # ============================================================
    # 5. Benchmark INT8 ONNX Runtime
    # ============================================================
    print("=" * 60)
    print("INT8 ONNX Runtime Benchmark")
    print("=" * 60)

    int8_onnx_results = benchmark_onnx_model(int8_onnx_path, test_loader, args.num_iterations, use_grid, onnx_providers)

    print(f"Results:")
    print(f"  Latency: {int8_onnx_results['avg_latency_ms']:.2f} ± {int8_onnx_results['std_latency_ms']:.2f} ms")
    print(f"  Throughput: {int8_onnx_results['throughput_samples_per_sec']:.2f} samples/sec")
    print()

    # ============================================================
    # 6. Comparison Summary
    # ============================================================
    print("=" * 60)
    print("Comparison Summary")
    print("=" * 60)
    print(f"\nModel Sizes:")
    print(f"  FP32 PyTorch: {fp32_size:.2f} MB")
    print(f"  FP32 ONNX:    {fp32_onnx_size:.2f} MB")
    print(f"  INT8 ONNX:    {int8_onnx_size:.2f} MB")
    print(f"  Compression:  {fp32_onnx_size / int8_onnx_size:.2f}x")

    print(f"\nLatency (lower is better):")
    print(f"  FP32 PyTorch:     {fp32_results['avg_latency_ms']:.2f} ms")
    print(f"  FP32 ONNX:        {fp32_onnx_results['avg_latency_ms']:.2f} ms")
    print(f"  INT8 ONNX:        {int8_onnx_results['avg_latency_ms']:.2f} ms")
    print(f"  Speedup (vs FP32 PyTorch): {fp32_results['avg_latency_ms'] / int8_onnx_results['avg_latency_ms']:.2f}x")
    print(f"  Speedup (vs FP32 ONNX):    {fp32_onnx_results['avg_latency_ms'] / int8_onnx_results['avg_latency_ms']:.2f}x")

    print(f"\nThroughput (higher is better):")
    print(f"  FP32 PyTorch:     {fp32_results['throughput_samples_per_sec']:.2f} samples/sec")
    print(f"  FP32 ONNX:        {fp32_onnx_results['throughput_samples_per_sec']:.2f} samples/sec")
    print(f"  INT8 ONNX:        {int8_onnx_results['throughput_samples_per_sec']:.2f} samples/sec")
    print(f"  Improvement (vs FP32 PyTorch): {int8_onnx_results['throughput_samples_per_sec'] / fp32_results['throughput_samples_per_sec']:.2f}x")
    print(f"  Improvement (vs FP32 ONNX):    {int8_onnx_results['throughput_samples_per_sec'] / fp32_onnx_results['throughput_samples_per_sec']:.2f}x")
    print()


if __name__ == "__main__":
    main()
