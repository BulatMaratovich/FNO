"""Benchmark real INT8 inference using PyTorch's quantization API."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
from torch.quantization import convert, prepare_qat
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
    size_mb = (param_size + buffer_size) / 1024**2
    return size_mb


def get_model_file_size_mb(filepath: Path) -> float:
    """Get file size in MB."""
    return filepath.stat().st_size / (1024 ** 2)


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

        print(f"✓ Loaded checkpoint from {checkpoint_path}")
    else:
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    return model


def convert_to_quantized_model(
    fp32_model: nn.Module,
    calibration_loader,
    device: torch.device,
) -> nn.Module:
    """Convert FP32 model to quantized INT8 model using PyTorch static quantization."""

    # Move to CPU for quantization (PyTorch quantization works on CPU)
    fp32_model_cpu = fp32_model.cpu()
    fp32_model_cpu.eval()

    # Fuse modules for better performance (Conv + BN + ReLU, etc.)
    # For FNO2d, we can fuse conv + activation layers
    print("  Preparing model for quantization...")

    # Configure quantization
    # Use fbgemm for x86 CPU (server), qnnpack for ARM
    backend = 'fbgemm'  # or 'qnnpack' for ARM
    fp32_model_cpu.qconfig = torch.quantization.get_default_qat_qconfig(backend)

    # Prepare for quantization (insert observers)
    torch.quantization.prepare(fp32_model_cpu, inplace=True)

    # Calibrate with representative data
    print("  Calibrating model...")
    fp32_model_cpu.eval()
    with torch.no_grad():
        for i, batch in enumerate(tqdm(calibration_loader, desc="  Calibration")):
            if i >= 100:  # Use 100 batches for calibration
                break

            x = batch["x"].cpu()
            grid = batch.get("grid")
            if grid is not None:
                grid = grid.cpu()

            try:
                _ = fp32_model_cpu(x, grid=grid)
            except Exception as e:
                print(f"    Warning during calibration: {e}")
                continue

    # Convert to quantized model
    print("  Converting to INT8...")
    quantized_model = torch.quantization.convert(fp32_model_cpu, inplace=False)

    return quantized_model


def benchmark_inference(
    model: nn.Module,
    dataloader,
    device: torch.device,
    num_iterations: int = 100,
    model_name: str = "Model",
) -> Dict[str, float]:
    """Benchmark model inference performance."""
    model.eval()
    model = model.to(device)

    # Warmup
    print(f"  Warming up ({10} iterations)...")
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= 10:
                break
            x = batch["x"].to(device)
            grid = batch.get("grid")
            if grid is not None:
                grid = grid.to(device)

            try:
                _ = model(x, grid=grid)
            except Exception as e:
                print(f"    Warmup error: {e}")
                continue

    # Benchmark
    print(f"  Benchmarking ({num_iterations} iterations)...")
    times = []
    total_samples = 0
    errors = 0

    with torch.no_grad():
        iterator = iter(dataloader)
        for i in tqdm(range(num_iterations), desc=f"  {model_name} inference", leave=False):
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

            try:
                _ = model(x, grid=grid)
            except Exception as e:
                errors += 1
                if errors < 5:
                    print(f"    Inference error: {e}")
                continue

            # Synchronize after forward pass
            if device.type == "cuda":
                torch.cuda.synchronize()

            end = time.perf_counter()

            times.append(end - start)
            total_samples += batch_size

    if errors > 0:
        print(f"  Warning: {errors} errors during benchmarking")

    if len(times) < 10:
        print(f"  Error: Not enough successful iterations")
        return {
            "avg_latency_ms": 0.0,
            "std_latency_ms": 0.0,
            "throughput_samples_per_sec": 0.0,
        }

    # Calculate statistics (skip first 10 for stability)
    times = times[10:] if len(times) > 10 else times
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
        description="Benchmark real INT8 inference performance"
    )
    parser.add_argument(
        "--runs_dir",
        type=str,
        default="runs",
        help="Directory containing model checkpoints"
    )
    parser.add_argument(
        "--config_dir",
        type=str,
        default="configs",
        help="Directory containing config files"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="int8_models",
        help="Output directory for INT8 models"
    )
    parser.add_argument(
        "--num_iterations",
        type=int,
        default=100,
        help="Number of benchmark iterations"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for benchmarking"
    )
    parser.add_argument(
        "--use_cpu",
        action="store_true",
        help="Force CPU inference (quantization requires CPU)"
    )

    args = parser.parse_args()

    configure_logging()

    # Setup paths
    project_root = Path(__file__).parent
    runs_dir = project_root / args.runs_dir
    config_dir = project_root / args.config_dir
    output_dir = project_root / args.output_dir

    output_dir.mkdir(exist_ok=True, parents=True)

    # Load base config
    base_config = load_config(str(config_dir / "base.yaml"))
    base_config["data"]["batch_size"] = args.batch_size

    set_random_seeds(42, True)

    # PyTorch quantization requires CPU
    device = torch.device("cpu")

    print(f"\n{'=' * 70}")
    print(f"Real INT8 Inference Benchmark")
    print(f"{'=' * 70}")
    print(f"Device: {device} (quantization requires CPU)")
    print(f"Batch size: {args.batch_size}")
    print(f"Iterations: {args.num_iterations}")
    print()

    # Create dataloaders
    train_loader, _, test_loader, _ = create_dataloaders(base_config, seed=42)
    calib_loader = train_loader  # Use training loader for calibration

    # Define models to benchmark
    models_to_benchmark = {
        "FP32": runs_dir / "fno_fp32" / "best.ckpt",
        "APOT-QAT": runs_dir / "fno_apot_qat" / "best.ckpt",
        "PACT-QAT": runs_dir / "fno_pact_qat" / "best.ckpt",
        "AdaRound-PTQ": runs_dir / "fno_adaround_ptq" / "best.ckpt",
        "QDrop-QAT": runs_dir / "fno_qdrop_qat" / "best.ckpt",
    }

    results = {}

    # Benchmark FP32 model
    print(f"\n{'=' * 70}")
    print(f"1. FP32 Model Benchmark")
    print(f"{'=' * 70}")

    fp32_checkpoint = models_to_benchmark["FP32"]
    fp32_model = load_model_from_checkpoint(base_config, str(fp32_checkpoint), device)
    fp32_size = get_model_size_mb(fp32_model)
    print(f"Model size: {fp32_size:.2f} MB")

    fp32_results = benchmark_inference(
        fp32_model, test_loader, device, args.num_iterations, "FP32"
    )
    results["FP32"] = {
        "size_mb": fp32_size,
        **fp32_results
    }

    print(f"Results:")
    print(f"  Latency: {fp32_results['avg_latency_ms']:.2f} ± {fp32_results['std_latency_ms']:.2f} ms")
    print(f"  Throughput: {fp32_results['throughput_samples_per_sec']:.2f} samples/sec")

    # Convert FP32 to INT8 and benchmark
    print(f"\n{'=' * 70}")
    print(f"2. FP32 → INT8 Conversion and Benchmark")
    print(f"{'=' * 70}")

    try:
        int8_model = convert_to_quantized_model(fp32_model, calib_loader, device)
        int8_size = get_model_size_mb(int8_model)
        print(f"INT8 model size: {int8_size:.2f} MB")
        print(f"Size reduction: {fp32_size / int8_size:.2f}x")

        # Save INT8 model
        int8_path = output_dir / "fno_fp32_to_int8.pth"
        torch.save(int8_model.state_dict(), int8_path)
        print(f"✓ Saved INT8 model to: {int8_path}")

        # Benchmark INT8
        int8_results = benchmark_inference(
            int8_model, test_loader, device, args.num_iterations, "INT8"
        )
        results["FP32→INT8"] = {
            "size_mb": int8_size,
            **int8_results
        }

        print(f"Results:")
        print(f"  Latency: {int8_results['avg_latency_ms']:.2f} ± {int8_results['std_latency_ms']:.2f} ms")
        print(f"  Throughput: {int8_results['throughput_samples_per_sec']:.2f} samples/sec")

    except Exception as e:
        print(f"✗ INT8 conversion failed: {e}")
        import traceback
        traceback.print_exc()

    # Summary
    print(f"\n{'=' * 70}")
    print(f"Benchmark Summary")
    print(f"{'=' * 70}")

    print(f"\n{'Model':<20} {'Size (MB)':<12} {'Latency (ms)':<15} {'Throughput':<15} {'Speedup':<10}")
    print(f"{'-'*20} {'-'*12} {'-'*15} {'-'*15} {'-'*10}")

    for model_name, res in results.items():
        latency = res['avg_latency_ms']
        throughput = res['throughput_samples_per_sec']
        speedup = fp32_results['avg_latency_ms'] / latency if latency > 0 else 0

        print(f"{model_name:<20} {res['size_mb']:<12.2f} {latency:<15.2f} {throughput:<15.2f} {speedup:<10.2f}x")

    print(f"\nNote: PyTorch's static quantization converts model to INT8 for real speedup on CPU")
    print(f"For GPU inference, consider TensorRT or other GPU-specific quantization")


if __name__ == "__main__":
    main()
