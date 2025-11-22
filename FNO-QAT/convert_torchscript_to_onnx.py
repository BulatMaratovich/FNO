"""Convert TorchScript models to ONNX format."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

try:
    import onnx
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("Warning: onnx/onnxruntime not available")


def convert_torchscript_to_onnx(
    torchscript_path: Path,
    onnx_path: Path,
    input_shape: tuple = (1, 4, 64, 64),
    use_grid: bool = True,
    opset_version: int = 17,  # Use opset 17 which is more stable
) -> bool:
    """Convert a TorchScript model to ONNX format."""
    print(f"\nConverting: {torchscript_path.name}")
    print(f"  Input shape: {input_shape}")

    try:
        # Load TorchScript model
        traced_model = torch.jit.load(str(torchscript_path))
        traced_model.eval()

        # Create dummy inputs
        dummy_x = torch.randn(input_shape)

        if use_grid:
            grid_shape = (input_shape[0], 3, input_shape[2], input_shape[3])
            dummy_grid = torch.randn(grid_shape)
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

        # Export to ONNX
        with torch.no_grad():
            torch.onnx.export(
                traced_model,
                dummy_inputs,
                str(onnx_path),
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=opset_version,
                do_constant_folding=True,
                verbose=False,
            )

        # Verify ONNX model
        if ONNX_AVAILABLE:
            onnx_model = onnx.load(str(onnx_path))
            onnx.checker.check_model(onnx_model)

            # Get sizes
            ts_size_mb = torchscript_path.stat().st_size / (1024 ** 2)
            onnx_size_mb = onnx_path.stat().st_size / (1024 ** 2)

            print(f"  TorchScript size: {ts_size_mb:.2f} MB")
            print(f"  ONNX size: {onnx_size_mb:.2f} MB")
            print(f"  ✓ Successfully converted to: {onnx_path}")
            return True

    except Exception as e:
        print(f"  ✗ Conversion failed: {e}")
        return False


def main() -> None:
    """Main conversion function."""
    if not ONNX_AVAILABLE:
        print("Error: ONNX not available. Install with: pip install onnx onnxruntime")
        return

    parser = argparse.ArgumentParser(
        description="Convert TorchScript models to ONNX format"
    )
    parser.add_argument(
        "--torchscript_dir",
        type=str,
        default="torchscript_models",
        help="Directory containing TorchScript models"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="onnx_models",
        help="Output directory for ONNX models"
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
        "--opset_version",
        type=int,
        default=17,
        help="ONNX opset version (default: 17, most stable)"
    )
    parser.add_argument(
        "--use_grid",
        action="store_true",
        default=True,
        help="Use grid input (default: True)"
    )

    args = parser.parse_args()

    # Setup paths
    project_root = Path(__file__).parent
    torchscript_dir = project_root / args.torchscript_dir
    output_dir = project_root / args.output_dir

    if not torchscript_dir.exists():
        print(f"Error: TorchScript directory not found: {torchscript_dir}")
        return

    output_dir.mkdir(exist_ok=True, parents=True)

    # Find all TorchScript models
    torchscript_models = list(torchscript_dir.glob("*.pt"))

    if not torchscript_models:
        print(f"No TorchScript models found in {torchscript_dir}")
        return

    input_shape = (args.batch_size, 4, args.height, args.width)  # 4 input channels

    print(f"\n{'=' * 70}")
    print(f"TorchScript to ONNX Conversion")
    print(f"{'=' * 70}")
    print(f"Input shape: {input_shape}")
    print(f"Opset version: {args.opset_version}")
    print(f"Output directory: {output_dir}")
    print(f"Models to convert: {len(torchscript_models)}")

    # Convert each model
    success_count = 0
    failed_models = []

    for ts_path in torchscript_models:
        onnx_path = output_dir / ts_path.with_suffix(".onnx").name

        success = convert_torchscript_to_onnx(
            torchscript_path=ts_path,
            onnx_path=onnx_path,
            input_shape=input_shape,
            use_grid=args.use_grid,
            opset_version=args.opset_version,
        )

        if success:
            success_count += 1
        else:
            failed_models.append(ts_path.stem)

    # Summary
    print(f"\n{'=' * 70}")
    print(f"Conversion Summary")
    print(f"{'=' * 70}")
    print(f"Successfully converted: {success_count}/{len(torchscript_models)} models")

    if failed_models:
        print(f"Failed models: {', '.join(failed_models)}")
    else:
        print(f"All models converted successfully!")

    print(f"\nONNX models saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
