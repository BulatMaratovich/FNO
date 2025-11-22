"""Optimized INT8 implementation using PyTorch's native quantized operations.

Uses torch.nn.quantized and torch.ao.quantization for real INT8 performance.
"""

from __future__ import annotations

from typing import List, Tuple
import copy

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.ao.quantization import get_default_qconfig, prepare, convert


class SpectralConv2dFP32(nn.Module):
    """2D spectral convolution - kept in FP32."""

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / max(in_channels * out_channels, 1)
        self.weight1_real = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2))
        self.weight1_imag = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2))
        self.weight2_real = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2))
        self.weight2_imag = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes1, modes2))

    @staticmethod
    def compl_mul2d(input_ft: Tensor, weights: Tensor) -> Tensor:
        return torch.einsum("bixy,ioxy->boxy", input_ft, weights)

    def forward(self, x: Tensor) -> Tensor:
        batch_size, _, height, width = x.shape

        input_dtype = x.dtype
        if x.dtype in (torch.float16, torch.bfloat16):
            x_fft = x.to(torch.float32)
        else:
            x_fft = x

        x_ft = torch.fft.rfft2(x_fft)

        w1 = torch.complex(self.weight1_real, self.weight1_imag)
        w2 = torch.complex(self.weight2_real, self.weight2_imag)

        out_ft = torch.zeros(
            batch_size,
            self.out_channels,
            height,
            width // 2 + 1,
            device=x_fft.device,
            dtype=torch.cfloat,
        )

        out_ft[:, :, : self.modes1, : self.modes2] = self.compl_mul2d(
            x_ft[:, :, : self.modes1, : self.modes2], w1
        )
        out_ft[:, :, -self.modes1 :, : self.modes2] = self.compl_mul2d(
            x_ft[:, :, -self.modes1 :, : self.modes2], w2
        )

        x_out = torch.fft.irfft2(out_ft, s=(height, width))

        if x_out.dtype != input_dtype:
            x_out = x_out.to(input_dtype)

        return x_out


class FNOBlockWrapper(nn.Module):
    """Wrapper for FNO block to enable quantization awareness."""

    def __init__(self, spectral_layer, pointwise_layer, activation):
        super().__init__()
        self.spectral = spectral_layer  # FP32
        self.pointwise = pointwise_layer  # Will be quantized
        self.activation = activation
        self.quant = torch.ao.quantization.QuantStub()
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x: Tensor) -> Tensor:
        # x is already quantized from previous layer or input
        # Dequantize for spectral (FP32), quantize pointwise path
        x_fp32 = self.dequant(x)
        spectral_out = self.spectral(x_fp32)

        # Pointwise stays quantized
        pointwise_out = self.pointwise(x)
        pointwise_out = self.dequant(pointwise_out)

        # Combine and requantize
        out = spectral_out + pointwise_out
        out = self.activation(out)
        out = self.quant(out)

        return out


class OptimizedQuantizedFNO2d(nn.Module):
    """Optimized quantized FNO2d using PyTorch's quantization framework."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 2,
        width: int = 64,
        n_layers: int = 4,
        modes1: int = 16,
        modes2: int = 16,
        use_grid: bool = True,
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

        # Quantization stubs
        self.quant = torch.ao.quantization.QuantStub()
        self.dequant = torch.ao.quantization.DeQuantStub()

        # Layers
        self.lift = nn.Conv2d(lift_in_channels, width, kernel_size=1)

        # FNO blocks
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            spectral = SpectralConv2dFP32(width, width, modes1, modes2)
            pointwise = nn.Conv2d(width, width, kernel_size=1)
            activation = nn.GELU()
            self.blocks.append(FNOBlockWrapper(spectral, pointwise, activation))

        self.proj = nn.Conv2d(width, out_channels, kernel_size=1)

    @staticmethod
    def _build_grid(height: int, width: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        xs = torch.linspace(0, 1, width, device=device, dtype=dtype)
        ys = torch.linspace(0, 1, height, device=device, dtype=dtype)
        y_grid, x_grid = torch.meshgrid(ys, xs, indexing="ij")
        zeros = torch.zeros_like(x_grid)
        return torch.stack([zeros, x_grid, y_grid])

    def _concat_grid(self, x: Tensor, grid: Tensor | None) -> Tensor:
        if not self.use_grid:
            return x
        if grid is None:
            _, _, h, w = x.shape
            grid = self._build_grid(h, w, x.device, x.dtype)
        if grid.dim() == 3:
            grid = grid.unsqueeze(0).repeat(x.shape[0], 1, 1, 1)
        return torch.cat([x, grid], dim=1)

    def forward(self, x: Tensor, grid: Tensor | None = None) -> Tensor:
        x = self._concat_grid(x, grid)

        # Quantize input
        x = self.quant(x)

        # Lift (quantized)
        x = self.lift(x)

        # FNO blocks
        for block in self.blocks:
            x = block(x)

        # Dequantize before projection
        x = self.dequant(x)

        # Projection (FP32 for now)
        x = self.proj(x)

        return x

    @staticmethod
    def from_float_model(
        float_model: nn.Module,
        calibration_loader=None,
        backend: str = 'fbgemm'
    ) -> 'OptimizedQuantizedFNO2d':
        """Convert float model to optimized quantized model using PyTorch quantization.

        Args:
            float_model: Float FNO2d model
            calibration_loader: DataLoader for calibration
            backend: 'fbgemm' for x86 CPU, 'qnnpack' for ARM

        Returns:
            Quantized model
        """
        print(f"Converting to optimized INT8 model (backend: {backend})...")

        # Create model with same architecture
        qmodel = OptimizedQuantizedFNO2d(
            in_channels=float_model.in_channels,
            out_channels=float_model.out_channels,
            width=float_model.width,
            n_layers=float_model.n_layers,
            modes1=float_model.modes1,
            modes2=float_model.modes2,
            use_grid=float_model.use_grid,
        )

        # Copy weights
        qmodel.lift.load_state_dict(float_model.lift.state_dict())
        qmodel.proj.load_state_dict(float_model.proj.state_dict())

        for i in range(qmodel.n_layers):
            # Copy pointwise weights
            qmodel.blocks[i].pointwise.load_state_dict(
                float_model.pointwise_layers[i].state_dict()
            )

            # Copy spectral weights
            qmodel.blocks[i].spectral.weight1_real.data.copy_(
                float_model.spectral_layers[i].weight1_real.data
            )
            qmodel.blocks[i].spectral.weight1_imag.data.copy_(
                float_model.spectral_layers[i].weight1_imag.data
            )
            qmodel.blocks[i].spectral.weight2_real.data.copy_(
                float_model.spectral_layers[i].weight2_real.data
            )
            qmodel.blocks[i].spectral.weight2_imag.data.copy_(
                float_model.spectral_layers[i].weight2_imag.data
            )

        # Set backend and qconfig
        torch.backends.quantized.engine = backend
        qmodel.qconfig = get_default_qconfig(backend)

        # Prepare for quantization
        print("  Preparing model for quantization...")
        qmodel_prepared = prepare(qmodel, inplace=False)

        # Calibrate if data provided
        if calibration_loader is not None:
            print(f"  Calibrating model...")
            qmodel_prepared.eval()
            with torch.no_grad():
                for i, batch in enumerate(calibration_loader):
                    if i >= 20:  # Calibrate with 20 batches
                        break

                    x = batch["x"].cpu()
                    grid = batch.get("grid")
                    if grid is not None:
                        grid = grid.cpu()

                    try:
                        _ = qmodel_prepared(x, grid=grid)
                    except Exception as e:
                        print(f"    Calibration warning: {e}")
                        continue

        # Convert to quantized model
        print("  Converting to INT8...")
        qmodel_int8 = convert(qmodel_prepared, inplace=False)

        print("✓ Quantization complete!")
        return qmodel_int8


def get_model_size_mb(model: nn.Module) -> float:
    """Calculate model size in MB."""
    param_size = 0
    buffer_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    return (param_size + buffer_size) / 1024**2
