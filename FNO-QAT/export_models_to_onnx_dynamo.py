"""Export trained FNO models (FP32 and quantized) to ONNX format using torch.onnx.dynamo_export."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn as nn

from quant_experiments.models import FNO2d
from quant_experiments.utils import configure_logging, load_config
from quant_experiments.benchmark_onnx import get_model_size_mb, get_onnx_model_size_mb

try:
    import onnx
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("Warning: onnx not available. Install with: pip install onnx onnxruntime")


def load_model_from_checkpoint(
    config: Dict[str, Any],
    checkpoint_path: str,
    device: torch.device = torch.device("cpu")
) -> nn.Module:
    """Load FNO model from checkpoint."""
    model_cfg = config["model"].copy()
    model = FNO2d(**model_cfg).to(device)

    if Path(checkpoint_path).exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)

        # Handle different checkpoint formats
        if "model_state" in state:
            model.load_state_dict(state["model_state"], strict=False)
        elif "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"], strict=False)
        elif "state_dict" in state:
            model.load_state_dict(state["state_dict"], strict=False)
        else:
            # Assume the checkpoint is the state dict itself
            model.load_state_dict(state, strict=False)

        print(f"✓ Loaded checkpoint from {checkpoint_path}")
    else:
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    return model


def export_to_onnx_dynamo(
    model: nn.Module,
    output_path: str,
    input_shape: tuple,
    use_grid: bool = True,
) -> None:
    """Export PyTorch model to ONNX format using dynamo_export."""
    model.eval()
    device = next(model.parameters()).device

    # Create dummy inputs
    dummy_x = torch.randn(input_shape, device=device)

    if use_grid:
        # Grid shape: [batch, 3, height, width]
        grid_shape = (input_shape[0], 3, input_shape[2], input_shape[3])
        dummy_grid = torch.randn(grid_shape, device=device)
        dummy_inputs = (dummy_x,)
        dummy_kwargs = {"grid": dummy_grid}
    else:
        dummy_inputs = (dummy_x,)
        dummy_kwargs = {}

    print(f"Exporting to ONNX (dynamo): {output_path}")

    with torch.no_grad():
        # Use torch.onnx.dynamo_export for better FFT support
        onnx_program = torch.onnx.dynamo_export(
            model,
            *dummy_inputs,
            **dummy_kwargs,
        )

        # Save the ONNX model
        onnx_program.save(output_path)

    print(f"ONNX export completed: {output_path}")


def export_model(
    model_name: str,
    checkpoint_path: Path,
    config_path: Path,
    output_dir: Path,
    input_shape: tuple = (1, 4, 64, 64),
) -> None:
    """Export a single model to ONNX format."""
    print(f"\n{'=' * 70}")
    print(f"Exporting: {model_name}")
    print(f"{'=' * 70}")

    # Load config
    config = load_config(str(config_path))

    # Load model on CPU for export
    device = torch.device("cpu")
    model = load_model_from_checkpoint(config, str(checkpoint_path), device)
    model.eval()

    # Get model size
    model_size_mb = get_model_size_mb(model)
    print(f"PyTorch model size: {model_size_mb:.2f} MB")

    # Export to ONNX
    use_grid = config["model"].get("use_grid", True)
    output_path = output_dir / f"{model_name}.onnx"

    try:
        export_to_onnx_dynamo(
            model=model,
            output_path=str(output_path),
            input_shape=input_shape,
            use_grid=use_grid,
        )

        # Verify ONNX model
        if ONNX_AVAILABLE:
            onnx_model = onnx.load(str(output_path))
            onnx.checker.check_model(onnx_model)
            print(f"✓ ONNX model validation passed")

        onnx_size_mb = get_onnx_model_size_mb(str(output_path))
        print(f"ONNX model size: {onnx_size_mb:.2f} MB")
        print(f"✓ Successfully exported to: {output_path}")

    except Exception as e:
        print(f"✗ Export failed: {e}")
        import traceback
        traceback.print_exc()
        raise


def main() -> None:
    """Main export function."""
    if not ONNX_AVAILABLE:
        print("Error: ONNX not available. Install with: pip install onnx onnxruntime")
        return

    parser = argparse.ArgumentParser(
        description="Export FNO models to ONNX format using dynamo_export"
    )
    parser.add_argument(
        "--runs_dir",
        type=str,
        default="runs",
        help="Directory containing model checkpoints"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="onnx_models",
        help="Output directory for ONNX models"
    )
    parser.add_argument(
        "--config_dir",
        type=str,
        default="configs",
        help="Directory containing config files"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for ONNX export"
    )
    parser.add_argument(
        "--height",
        type=int,
        default=64,
        help="Input height"
    )
    parser.add_argument(
        "--width",
        type=int,
        default=64,
        help="Input width"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Specific models to export (default: all)"
    )

    args = parser.parse_args()

    configure_logging()

    # Setup paths
    project_root = Path(__file__).parent
    runs_dir = project_root / args.runs_dir
    output_dir = project_root / args.output_dir
    config_dir = project_root / args.config_dir

    output_dir.mkdir(exist_ok=True, parents=True)

    # Define models to export
    models_to_export = {
        "fno_fp32": {
            "checkpoint": runs_dir / "fno_fp32" / "best.ckpt",
            "config": config_dir / "base.yaml",
        },
        "fno_apot_qat": {
            "checkpoint": runs_dir / "fno_apot_qat" / "best.ckpt",
            "config": config_dir / "quant_apot.yaml",
        },
        "fno_pact_qat": {
            "checkpoint": runs_dir / "fno_pact_qat" / "best.ckpt",
            "config": config_dir / "quant_pact.yaml",
        },
        "fno_adaround_ptq": {
            "checkpoint": runs_dir / "fno_adaround_ptq" / "best.ckpt",
            "config": config_dir / "quant_adaround.yaml",
        },
        "fno_qdrop_qat": {
            "checkpoint": runs_dir / "fno_qdrop_qat" / "best.ckpt",
            "config": config_dir / "quant_qdrop.yaml",
        },
    }

    # Filter models if specified
    if args.models:
        models_to_export = {
            k: v for k, v in models_to_export.items() if k in args.models
        }

    # Get input shape from config
    base_config = load_config(str(config_dir / "base.yaml"))
    in_channels = base_config["model"]["in_channels"]
    input_shape = (args.batch_size, in_channels, args.height, args.width)

    print(f"\n{'=' * 70}")
    print(f"FNO Models to ONNX Export (using dynamo_export)")
    print(f"{'=' * 70}")
    print(f"Input shape: {input_shape}")
    print(f"Output directory: {output_dir}")
    print(f"Models to export: {len(models_to_export)}")

    # Export each model
    success_count = 0
    failed_models = []

    for model_name, model_info in models_to_export.items():
        checkpoint_path = model_info["checkpoint"]
        config_path = model_info["config"]

        if not checkpoint_path.exists():
            print(f"\n✗ Skipping {model_name}: checkpoint not found at {checkpoint_path}")
            failed_models.append(model_name)
            continue

        if not config_path.exists():
            print(f"\n✗ Skipping {model_name}: config not found at {config_path}")
            failed_models.append(model_name)
            continue

        try:
            export_model(
                model_name=model_name,
                checkpoint_path=checkpoint_path,
                config_path=config_path,
                output_dir=output_dir,
                input_shape=input_shape,
            )
            success_count += 1
        except Exception as e:
            print(f"✗ Failed to export {model_name}: {e}")
            failed_models.append(model_name)

    # Summary
    print(f"\n{'=' * 70}")
    print(f"Export Summary")
    print(f"{'=' * 70}")
    print(f"Successfully exported: {success_count}/{len(models_to_export)} models")

    if failed_models:
        print(f"Failed models: {', '.join(failed_models)}")
    else:
        print(f"All models exported successfully!")

    print(f"\nONNX models saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
