"""Model definitions for FNO-based waterflood forecasting."""

from __future__ import annotations

from typing import List

import torch
from torch import Tensor, nn


class SpectralConv2d(nn.Module):
    """2D spectral convolution using FFTs with truncated frequency modes."""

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
        # input_ft: [B, in_c, H, W]
        # weights: [in_c, out_c, H, W]
        return torch.einsum("bixy,ioxy->boxy", input_ft, weights)

    def forward(self, x: Tensor) -> Tensor:
        batch_size, _, height, width = x.shape

        # cuFFT has strict constraints for half precision; keep FFT in float32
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
            x_ft[:, :, : self.modes1, : self.modes2],
            w1,
        )
        out_ft[:, :, -self.modes1 :, : self.modes2] = self.compl_mul2d(
            x_ft[:, :, -self.modes1 :, : self.modes2],
            w2,
        )
        x_out = torch.fft.irfft2(out_ft, s=(height, width))
        if x_out.dtype != input_dtype:
            x_out = x_out.to(input_dtype)
        return x_out


class FNO2d(nn.Module):
    """Fourier Neural Operator for 2D fields."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 2,
        width: int = 64,
        n_layers: int = 4,
        modes1: int = 16,
        modes2: int = 16,
        use_grid: bool = True,
        dropout: float = 0.0,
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
        self.lift = nn.Conv2d(lift_in_channels, width, kernel_size=1)
        self.spectral_layers = nn.ModuleList(
            [SpectralConv2d(width, width, modes1, modes2) for _ in range(n_layers)]
        )
        self.pointwise_layers = nn.ModuleList(
            [nn.Conv2d(width, width, kernel_size=1) for _ in range(n_layers)]
        )
        self.activation = nn.GELU()
        self.dropout = nn.Dropout2d(dropout) if dropout and dropout > 0 else nn.Identity()
        self.proj = nn.Conv2d(width, out_channels, kernel_size=1)

    @staticmethod
    def _build_grid(height: int, width: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        xs = torch.linspace(0, 1, width, device=device, dtype=dtype)
        ys = torch.linspace(0, 1, height, device=device, dtype=dtype)
        y_grid, x_grid = torch.meshgrid(ys, xs, indexing="ij")
        zeros = torch.zeros_like(x_grid)
        return torch.stack([zeros, x_grid, y_grid])  # [3, H, W] (time placeholder is zeros)

    def _concat_grid(self, x: Tensor, grid: Tensor | None) -> Tensor:
        if not self.use_grid:
            return x
        if grid is None:
            _, _, h, w = x.shape
            grid = self._build_grid(h, w, x.device, x.dtype)
        if grid.dim() == 3:
            grid = grid.unsqueeze(0).repeat(x.shape[0], 1, 1, 1)
        return torch.cat([x, grid], dim=1)

    def quantizable_modules(self) -> List[nn.Conv2d]:
        convs: List[nn.Conv2d] = []
        convs.append(self.lift)
        convs.extend(self.pointwise_layers)
        convs.append(self.proj)
        return convs

    def forward(self, x: Tensor, grid: Tensor | None = None) -> Tensor:
        x = self._concat_grid(x, grid)
        x = self.lift(x)
        for spectral, pointwise in zip(self.spectral_layers, self.pointwise_layers):
            out = spectral(x) + pointwise(x)
            out = self.activation(out)
            out = self.dropout(out)
            x = out
        return self.proj(x)
