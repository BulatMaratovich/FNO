"""Train FNO with FFT Quantization-Aware Training.

Three approaches:
1. Frequency-Adaptive QAT
2. Logarithmic QAT
3. Mixed Precision QAT (recommended)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn as nn
from tqdm import tqdm

from quant_experiments.data import create_dataloaders
from quant_experiments.utils import configure_logging, load_config, set_random_seeds
from quant_experiments.fft_quantization_research import (
    FrequencyAdaptiveQuantFFT,
    LogarithmicQuantFFT,
    MixedPrecisionFFT,
)


class FNO2d_FFT_QAT(nn.Module):
    """FNO2d with quantized FFT layers for QAT training."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 2,
        width: int = 64,
        n_layers: int = 4,
        modes1: int = 16,
        modes2: int = 16,
        use_grid: bool = True,
        fft_layer_type: str = "mixed_precision",  # or "frequency_adaptive", "logarithmic"
        n_bands: int = 4,  # for frequency_adaptive
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.width = width
        self.n_layers = n_layers
        self.modes1 = modes1
        self.modes2 = modes2
        self.use_grid = use_grid

        lift_in_channels = in_channels + (3 if use_grid else 0)

        # Lift layer
        self.lift = nn.Conv2d(lift_in_channels, width, kernel_size=1)

        # Spectral layers with quantization
        self.spectral_layers = nn.ModuleList()
        for _ in range(n_layers):
            if fft_layer_type == "frequency_adaptive":
                layer = FrequencyAdaptiveQuantFFT(width, modes1, modes2, n_bands=n_bands)
            elif fft_layer_type == "logarithmic":
                layer = LogarithmicQuantFFT(width, modes1, modes2)
            elif fft_layer_type == "mixed_precision":
                layer = MixedPrecisionFFT(width, modes1, modes2)
            else:
                raise ValueError(f"Unknown FFT layer type: {fft_layer_type}")
            self.spectral_layers.append(layer)

        # Pointwise layers
        self.pointwise_layers = nn.ModuleList(
            [nn.Conv2d(width, width, kernel_size=1) for _ in range(n_layers)]
        )

        # Activation
        self.activation = nn.GELU()

        # Projection
        self.proj = nn.Conv2d(width, out_channels, kernel_size=1)

    @staticmethod
    def _build_grid(height: int, width: int, device: torch.device, dtype: torch.dtype):
        xs = torch.linspace(0, 1, width, device=device, dtype=dtype)
        ys = torch.linspace(0, 1, height, device=device, dtype=dtype)
        y_grid, x_grid = torch.meshgrid(ys, xs, indexing="ij")
        zeros = torch.zeros_like(x_grid)
        return torch.stack([zeros, x_grid, y_grid])

    def _concat_grid(self, x: torch.Tensor, grid: torch.Tensor | None) -> torch.Tensor:
        if not self.use_grid:
            return x
        if grid is None:
            _, _, h, w = x.shape
            grid = self._build_grid(h, w, x.device, x.dtype)
        if grid.dim() == 3:
            grid = grid.unsqueeze(0).repeat(x.shape[0], 1, 1, 1)
        return torch.cat([x, grid], dim=1)

    def forward(self, x: torch.Tensor, grid: torch.Tensor | None = None) -> torch.Tensor:
        x = self._concat_grid(x, grid)
        x = self.lift(x)

        for spectral, pointwise in zip(self.spectral_layers, self.pointwise_layers):
            x1 = spectral(x)
            x2 = pointwise(x)
            x = x1 + x2
            x = self.activation(x)

        x = self.proj(x)
        return x


def train_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> Dict[str, float]:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch in pbar:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        grid = batch.get("grid")
        if grid is not None:
            grid = grid.to(device)

        optimizer.zero_grad()

        # Forward pass (with fake quantization)
        output = model(x, grid=grid)
        loss = criterion(output, y)

        # Backward pass
        loss.backward()

        # Gradient clipping for stability (especially for quantization scales)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        # Clamp scales to positive values (they must be > 0)
        with torch.no_grad():
            for module in model.modules():
                if hasattr(module, 'scale_activation'):
                    module.scale_activation.data.clamp_(min=1e-6)
                if hasattr(module, 'scale_weight'):
                    module.scale_weight.data.clamp_(min=1e-6)
                if hasattr(module, 'scale_real'):
                    module.scale_real.data.clamp_(min=1e-6)
                if hasattr(module, 'scale_imag'):
                    module.scale_imag.data.clamp_(min=1e-6)
                if hasattr(module, 'scale_bands'):
                    module.scale_bands.data.clamp_(min=1e-6)

        total_loss += loss.item()
        num_batches += 1

        pbar.set_postfix({"loss": loss.item()})

    avg_loss = total_loss / num_batches
    return {"train_loss": avg_loss}


def validate(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Validate model."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation", leave=False):
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            grid = batch.get("grid")
            if grid is not None:
                grid = grid.to(device)

            output = model(x, grid=grid)
            loss = criterion(output, y)

            total_loss += loss.item()
            num_batches += 1

    avg_loss = total_loss / num_batches
    return {"val_loss": avg_loss}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FNO with FFT-QAT")
    parser.add_argument(
        "--fft_type",
        type=str,
        default="mixed_precision",
        choices=["frequency_adaptive", "logarithmic", "mixed_precision"],
        help="FFT quantization type",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of epochs",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to use",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory",
    )
    parser.add_argument(
        "--n_bands",
        type=int,
        default=4,
        help="Number of frequency bands (for frequency_adaptive)",
    )

    args = parser.parse_args()

    configure_logging()

    # Setup paths
    project_root = Path(__file__).parent
    config_path = project_root / args.config

    # Load config
    config = load_config(str(config_path))
    set_random_seeds(42, True)

    # Device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Output directory
    if args.output_dir is None:
        output_dir = project_root / "runs" / f"fno_{args.fft_type}_qat"
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 80}")
    print(f"Training FNO with FFT-QAT")
    print(f"{'=' * 80}")
    print(f"FFT Type: {args.fft_type}")
    print(f"Device: {device}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.lr}")
    print(f"Output dir: {output_dir}")
    if args.fft_type == "frequency_adaptive":
        print(f"Frequency bands: {args.n_bands}")
    print(f"{'=' * 80}\n")

    # Create dataloaders
    train_loader, val_loader, _, _ = create_dataloaders(config, seed=42)

    # Create model
    model_cfg = config["model"].copy()
    # Remove unsupported parameters
    model_cfg.pop("dropout", None)

    model = FNO2d_FFT_QAT(
        **model_cfg,
        fft_layer_type=args.fft_type,
        n_bands=args.n_bands,
    ).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}\n")

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, verbose=True
    )

    # Training loop
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 80)

        # Train
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        print(f"Train loss: {train_metrics['train_loss']:.6f}")

        # Validate
        val_metrics = validate(model, val_loader, criterion, device)
        print(f"Val loss: {val_metrics['val_loss']:.6f}")

        # Learning rate scheduler
        scheduler.step(val_metrics["val_loss"])

        # Save best model
        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            checkpoint = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "train_loss": train_metrics["train_loss"],
                "val_loss": val_metrics["val_loss"],
                "config": config,
                "fft_type": args.fft_type,
            }
            torch.save(checkpoint, output_dir / "best.ckpt")
            print(f"✓ Saved best model (val_loss: {best_val_loss:.6f})")

        # Save latest
        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "train_loss": train_metrics["train_loss"],
            "val_loss": val_metrics["val_loss"],
            "config": config,
            "fft_type": args.fft_type,
        }
        torch.save(checkpoint, output_dir / "latest.ckpt")

    print(f"\n{'=' * 80}")
    print(f"Training complete!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Model saved to: {output_dir}")
    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    main()
