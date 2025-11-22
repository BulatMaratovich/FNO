"""Benchmark FP32 vs FP16 (half precision) on GPU.

FP16 provides real speedup on modern GPUs with Tensor Cores (RTX 4080, etc.)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict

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


def benchmark_model(
    model: nn.Module,
    dataloader,
    device: torch.device,
    num_iterations: int = 100,
    name: str = "Model",
    use_amp: bool = False,
) -> Dict[str, float]:
    """Benchmark model inference."""
    model.eval()

    # Warmup
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=use_amp):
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

            torch.cuda.synchronize()
            start = time.perf_counter()

            with torch.cuda.amp.autocast(enabled=use_amp):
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


def evaluate_accuracy(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> float:
    """Evaluate model accuracy."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=use_amp):
            for batch in tqdm(dataloader, desc="  Evaluating", leave=False):
                x = batch["x"].to(device)
                y = batch["y"].to(device)
                grid = batch.get("grid")
                if grid is not None:
                    grid = grid.to(device)

                output = model(x, grid=grid)
                loss = criterion(output.float(), y.float())  # Loss in FP32

                total_loss += loss.item()
                num_batches += 1

    return total_loss / num_batches


def main():
    parser = argparse.ArgumentParser(description="Benchmark FP32 vs FP16")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--checkpoint", type=str, default="runs/fno_fp32/best.ckpt")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_iterations", type=int, default=100)

    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available! FP16 benchmark requires GPU.")
        return

    configure_logging()

    project_root = Path(__file__).parent
    config = load_config(str(project_root / args.config))
    config["data"]["batch_size"] = args.batch_size

    set_random_seeds(42, True)

    device = torch.device("cuda")

    print(f"\n{'=' * 70}")
    print(f"FP32 vs FP16 Benchmark")
    print(f"{'=' * 70}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Batch size: {args.batch_size}")
    print(f"Iterations: {args.num_iterations}")
    print(f"{'=' * 70}\n")

    # Create dataloaders
    _, _, test_loader, _ = create_dataloaders(config, seed=42)

    # Load model
    print("Loading model...")
    model_cfg = config["model"].copy()
    model = FNO2d(**model_cfg).to(device)

    checkpoint_path = project_root / args.checkpoint
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if "model_state" in state:
            model.load_state_dict(state["model_state"], strict=False)
        else:
            model.load_state_dict(state, strict=False)
        print("✓ Loaded checkpoint")
    else:
        print(f"⚠ Checkpoint not found: {checkpoint_path}")
        print("Using random weights")

    model.eval()

    criterion = nn.MSELoss()

    # ========================================
    # 1. FP32 Benchmark
    # ========================================
    print(f"\n{'-' * 70}")
    print("1. FP32 (baseline)")
    print(f"{'-' * 70}")

    fp32_size = get_model_size_mb(model)
    print(f"Model size: {fp32_size:.2f} MB")

    # Accuracy
    fp32_loss = evaluate_accuracy(model, test_loader, criterion, device, use_amp=False)
    print(f"Test loss: {fp32_loss:.6f}")

    # Speed
    fp32_results = benchmark_model(model, test_loader, device, args.num_iterations, "FP32", use_amp=False)
    print(f"Latency: {fp32_results['avg_latency_ms']:.2f} ± {fp32_results['std_latency_ms']:.2f} ms")
    print(f"Throughput: {fp32_results['throughput']:.2f} samples/sec")

    # ========================================
    # 2. FP16 with AMP (Automatic Mixed Precision)
    # ========================================
    print(f"\n{'-' * 70}")
    print("2. FP16 (Automatic Mixed Precision)")
    print(f"{'-' * 70}")

    # Note: With AMP, model stays FP32 but computations happen in FP16
    print(f"Model size: {fp32_size:.2f} MB (model weights stay FP32, compute in FP16)")

    # Accuracy
    fp16_amp_loss = evaluate_accuracy(model, test_loader, criterion, device, use_amp=True)
    print(f"Test loss: {fp16_amp_loss:.6f}")

    # Speed
    fp16_amp_results = benchmark_model(model, test_loader, device, args.num_iterations, "FP16-AMP", use_amp=True)
    print(f"Latency: {fp16_amp_results['avg_latency_ms']:.2f} ± {fp16_amp_results['std_latency_ms']:.2f} ms")
    print(f"Throughput: {fp16_amp_results['throughput']:.2f} samples/sec")

    # ========================================
    # 3. FP16 Native - SKIPPED for FNO
    # ========================================
    print(f"\n{'-' * 70}")
    print("3. FP16 Native (model.half()) - SKIPPED")
    print(f"{'-' * 70}")
    print("⚠ PyTorch doesn't support ComplexHalf for FFT operations")
    print("  Error: 'baddbmm_cuda' not implemented for 'ComplexHalf'")
    print("  FFT requires FP32 complex numbers")
    print("")
    print("→ Use AMP instead - it automatically keeps FFT in FP32")

    # Use AMP results as "best FP16"
    fp16_native_loss = fp16_amp_loss
    fp16_native_results = fp16_amp_results
    fp16_size = fp32_size  # Same size since we can't do native FP16

    # ========================================
    # Summary
    # ========================================
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")

    print(f"\n{'Model':<20} {'Size (MB)':<12} {'Loss':<12} {'Latency (ms)':<15} {'Speedup':<10}")
    print(f"{'-' * 20} {'-' * 12} {'-' * 12} {'-' * 15} {'-' * 10}")

    baseline_latency = fp32_results['avg_latency_ms']

    print(f"{'FP32':<20} {fp32_size:<12.2f} {fp32_loss:<12.6f} {fp32_results['avg_latency_ms']:<15.2f} {'1.00x':<10}")

    speedup_amp = baseline_latency / fp16_amp_results['avg_latency_ms']
    print(f"{'FP16 (AMP)':<20} {fp32_size:<12.2f} {fp16_amp_loss:<12.6f} {fp16_amp_results['avg_latency_ms']:<15.2f} {speedup_amp:.2f}x")

    print(f"\n{'-' * 70}")
    print("Analysis:")
    print(f"{'-' * 70}")

    best_speedup = max(speedup_amp, speedup_native)
    if best_speedup > 1.3:
        print(f"✓ FP16 gives {best_speedup:.2f}x speedup!")
        print(f"  RTX 4080 Tensor Cores accelerate FP16 operations")
    elif best_speedup > 1.1:
        print(f"→ FP16 gives modest {best_speedup:.2f}x speedup")
        print(f"  May be memory-bound rather than compute-bound")
    else:
        print(f"→ FP16 speedup is minimal ({best_speedup:.2f}x)")
        print(f"  Model may be memory-bound or batch size too small")

    loss_diff = abs(fp16_native_loss - fp32_loss) / fp32_loss * 100
    if loss_diff < 1:
        print(f"✓ Accuracy loss is negligible ({loss_diff:.2f}%)")
    elif loss_diff < 5:
        print(f"→ Accuracy loss is acceptable ({loss_diff:.2f}%)")
    else:
        print(f"⚠ Accuracy loss is significant ({loss_diff:.2f}%)")

    print(f"\n{'-' * 70}")
    print("Recommendations:")
    print(f"{'-' * 70}")
    print("• Use FP16 (AMP) for easy integration - just wrap with autocast()")
    print("• Use FP16 (Native) for maximum speedup and memory savings")
    print("• For production: test accuracy on your specific task")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
