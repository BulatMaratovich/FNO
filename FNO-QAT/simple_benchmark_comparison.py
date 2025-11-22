"""Simple benchmark comparing FP32 vs QAT models (with fake quantization).

Note: This benchmarks fake-quantized models, which won't show real INT8 speedup.
Real INT8 speedup requires ONNX/TensorRT export or specialized quantization backends.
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


def load_model_from_checkpoint(
    config: Dict[str, Any],
    checkpoint_path: str,
    device: torch.device
) -> nn.Module:
    """Load model from checkpoint."""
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
        description="Benchmark FP32 vs QAT models"
    )
    parser.add_argument(
        "--runs_dir",
        type=str,
        default="runs",
        help="Directory containing checkpoints"
    )
    parser.add_argument(
        "--config_dir",
        type=str,
        default="configs",
        help="Directory containing configs"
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
        "--use_cuda",
        action="store_true",
        help="Use CUDA if available"
    )

    args = parser.parse_args()

    configure_logging()

    # Setup paths
    project_root = Path(__file__).parent
    runs_dir = project_root / args.runs_dir
    config_dir = project_root / args.config_dir

    # Load base config
    base_config = load_config(str(config_dir / "base.yaml"))
    base_config["data"]["batch_size"] = args.batch_size

    set_random_seeds(42, True)

    device = torch.device("cuda" if args.use_cuda and torch.cuda.is_available() else "cpu")

    print(f"\n{'=' * 80}")
    print(f"FNO Models Benchmark Comparison")
    print(f"{'=' * 80}")
    print(f"Device: {device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Iterations: {args.num_iterations}")
    print(f"\nNote: QAT models use fake-quantization (no real INT8 speedup expected)")
    print(f"{'=' * 80}\n")

    # Create dataloader
    _, _, test_loader, _ = create_dataloaders(base_config, seed=42)

    # Define models
    models_info = {
        "FP32 Baseline": {
            "checkpoint": runs_dir / "fno_fp32" / "best.ckpt",
            "config": config_dir / "base.yaml",
        },
        "APOT-QAT": {
            "checkpoint": runs_dir / "fno_apot_qat" / "best.ckpt",
            "config": config_dir / "quant_apot.yaml",
        },
        "PACT-QAT": {
            "checkpoint": runs_dir / "fno_pact_qat" / "best.ckpt",
            "config": config_dir / "quant_pact.yaml",
        },
        "AdaRound-PTQ": {
            "checkpoint": runs_dir / "fno_adaround_ptq" / "best.ckpt",
            "config": config_dir / "quant_adaround.yaml",
        },
        "QDrop-QAT": {
            "checkpoint": runs_dir / "fno_qdrop_qat" / "best.ckpt",
            "config": config_dir / "quant_qdrop.yaml",
        },
    }

    results = {}

    # Benchmark each model
    for model_name, info in models_info.items():
        print(f"\n{'-' * 80}")
        print(f"Benchmarking: {model_name}")
        print(f"{'-' * 80}")

        checkpoint_path = info["checkpoint"]
        config_path = info["config"]

        if not checkpoint_path.exists():
            print(f"✗ Checkpoint not found: {checkpoint_path}")
            continue

        if not config_path.exists():
            print(f"✗ Config not found: {config_path}")
            continue

        try:
            config = load_config(str(config_path))
            config["data"]["batch_size"] = args.batch_size

            model = load_model_from_checkpoint(config, str(checkpoint_path), device)
            model_size = get_model_size_mb(model)
            print(f"Model size: {model_size:.2f} MB")

            bench_results = benchmark_model(
                model, test_loader, device, args.num_iterations, model_name
            )

            results[model_name] = {
                "size_mb": model_size,
                **bench_results
            }

            print(f"Latency: {bench_results['avg_latency_ms']:.2f} ± {bench_results['std_latency_ms']:.2f} ms")
            print(f"Throughput: {bench_results['throughput_samples_per_sec']:.2f} samples/sec")

        except Exception as e:
            print(f"✗ Failed to benchmark {model_name}: {e}")
            import traceback
            traceback.print_exc()

    # Summary table
    print(f"\n{'=' * 80}")
    print(f"BENCHMARK SUMMARY")
    print(f"{'=' * 80}\n")

    if not results:
        print("No results to display")
        return

    # Get FP32 baseline
    fp32_latency = results.get("FP32 Baseline", {}).get("avg_latency_ms", 1.0)
    fp32_throughput = results.get("FP32 Baseline", {}).get("throughput_samples_per_sec", 1.0)

    print(f"{'Model':<20} {'Size (MB)':<12} {'Latency (ms)':<15} {'Throughput':<18} {'vs FP32':<12}")
    print(f"{'-'*20} {'-'*12} {'-'*15} {'-'*18} {'-'*12}")

    for model_name, res in results.items():
        latency = res['avg_latency_ms']
        throughput = res['throughput_samples_per_sec']
        speedup = fp32_latency / latency if latency > 0 else 0

        # Color coding
        if "FP32" in model_name:
            marker = "  (baseline)"
        elif speedup > 1.0:
            marker = f" {speedup:.2f}x faster"
        else:
            marker = f" {1/speedup:.2f}x slower"

        print(f"{model_name:<20} {res['size_mb']:<12.2f} {latency:<15.2f} {throughput:<18.2f} {marker}")

    print(f"\n{'-' * 80}")
    print(f"\nINTERPRETATION:")
    print(f"• QAT models use 'fake quantization' during training")
    print(f"• Fake-quant adds quantization/dequantization operations in FP32")
    print(f"• This INCREASES latency (no real INT8 benefit)")
    print(f"• Real INT8 speedup requires export to:")
    print(f"  - ONNX Runtime INT8 (CPU)")
    print(f"  - TensorRT INT8 (NVIDIA GPU)")
    print(f"  - CoreML INT8 (Apple)")
    print(f"\n• TorchScript models exported to: {project_root / 'torchscript_models'}")
    print(f"• For production INT8 inference, convert TorchScript → ONNX → INT8")
    print(f"  (Blocked by FFT operations not supported in ONNX)")
    print(f"\nALTERNATIVES for real INT8:")
    print(f"• Use TorchScript models directly (good performance)")
    print(f"• Implement custom INT8 kernels for spectral layers")
    print(f"• Use NVIDIA TensorRT with custom plugins")
    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    main()
