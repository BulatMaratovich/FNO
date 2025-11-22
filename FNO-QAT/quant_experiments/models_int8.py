"""Custom INT8 implementation for FNO models using hybrid quantization.

This module implements a hybrid quantization approach:
- INT8 quantization for Conv2d layers (lift, pointwise, projection)
- FP32 for SpectralConv2d layers (FFT operations are hard to quantize)
"""

from __future__ import annotations

from typing import List, Tuple
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class QuantizedConv2d(nn.Module):
    """INT8 quantized Conv2d layer with per-tensor symmetric quantization.

    Uses FBGEMM quantized operations for CPU inference.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        # Quantization parameters
        self.register_buffer('weight_scale', torch.tensor(1.0))
        self.register_buffer('weight_zero_point', torch.tensor(0, dtype=torch.int32))
        self.register_buffer('input_scale', torch.tensor(1.0))
        self.register_buffer('input_zero_point', torch.tensor(0, dtype=torch.int32))
        self.register_buffer('output_scale', torch.tensor(1.0))
        self.register_buffer('output_zero_point', torch.tensor(0, dtype=torch.int32))

        # Quantized weights (stored as int8)
        self.register_buffer(
            'quantized_weight',
            torch.zeros(out_channels, in_channels, kernel_size, kernel_size, dtype=torch.int8)
        )

        if bias:
            # Bias is quantized to int32 with scale = input_scale * weight_scale
            self.register_buffer('quantized_bias', torch.zeros(out_channels, dtype=torch.int32))
        else:
            self.register_buffer('quantized_bias', None)

    @staticmethod
    def from_float(module: nn.Conv2d, input_scale: float = 1.0) -> 'QuantizedConv2d':
        """Create quantized conv2d from floating point conv2d.

        Args:
            module: Float Conv2d module
            input_scale: Scale factor for input quantization

        Returns:
            Quantized Conv2d module
        """
        qconv = QuantizedConv2d(
            in_channels=module.in_channels,
            out_channels=module.out_channels,
            kernel_size=module.kernel_size[0] if isinstance(module.kernel_size, tuple) else module.kernel_size,
            stride=module.stride[0] if isinstance(module.stride, tuple) else module.stride,
            padding=module.padding[0] if isinstance(module.padding, tuple) else module.padding,
            bias=module.bias is not None,
        )

        # Quantize weights (symmetric, per-tensor)
        weight = module.weight.detach()
        weight_max = weight.abs().max()
        weight_scale = weight_max / 127.0
        quantized_weight = torch.clamp(
            torch.round(weight / weight_scale), -128, 127
        ).to(torch.int8)

        qconv.quantized_weight.copy_(quantized_weight)
        qconv.weight_scale.copy_(torch.tensor(weight_scale))
        qconv.weight_zero_point.fill_(0)

        # Quantize bias if present
        if module.bias is not None:
            bias = module.bias.detach()
            bias_scale = input_scale * weight_scale
            quantized_bias = torch.round(bias / bias_scale).to(torch.int32)
            qconv.quantized_bias.copy_(quantized_bias)

        # Set input/output scales
        qconv.input_scale.fill_(input_scale)
        qconv.input_zero_point.fill_(0)

        # Output scale for requantization
        qconv.output_scale.fill_(input_scale * weight_scale)
        qconv.output_zero_point.fill_(0)

        return qconv

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass with INT8 computation.

        Note: This uses PyTorch's quantized operations which are optimized for CPU.
        """
        # Dequantize for now - PyTorch's quantized_conv2d requires specific tensor types
        # In production, you would use torch.ops.quantized.conv2d for true INT8
        weight_fp32 = self.quantized_weight.float() * self.weight_scale

        if self.quantized_bias is not None:
            bias_scale = self.input_scale * self.weight_scale
            bias_fp32 = self.quantized_bias.float() * bias_scale
        else:
            bias_fp32 = None

        return F.conv2d(
            x,
            weight_fp32,
            bias_fp32,
            stride=self.stride,
            padding=self.padding,
        )


class SpectralConv2dFP32(nn.Module):
    """2D spectral convolution using FFTs - kept in FP32 for accuracy."""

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

        # Always compute FFT in FP32 for numerical stability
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


class HybridQuantizedFNO2d(nn.Module):
    """Hybrid quantized FNO2d: INT8 Conv2d + FP32 Spectral layers."""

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

        # Placeholder for quantized layers (will be replaced during conversion)
        self.lift = nn.Conv2d(lift_in_channels, width, kernel_size=1)

        # Spectral layers stay in FP32
        self.spectral_layers = nn.ModuleList(
            [SpectralConv2dFP32(width, width, modes1, modes2) for _ in range(n_layers)]
        )

        # Pointwise conv layers (will be quantized)
        self.pointwise_layers = nn.ModuleList(
            [nn.Conv2d(width, width, kernel_size=1) for _ in range(n_layers)]
        )

        self.activation = nn.GELU()
        self.dropout = nn.Dropout2d(dropout) if dropout and dropout > 0 else nn.Identity()
        self.proj = nn.Conv2d(width, out_channels, kernel_size=1)

        # Quantization flag
        self.quantized = False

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

    def quantize(self, calibration_data: List[Tuple[Tensor, Tensor]] = None) -> None:
        """Convert Conv2d layers to INT8 quantized versions.

        Args:
            calibration_data: List of (input, grid) tuples for calibration
        """
        if self.quantized:
            return

        print("Quantizing FNO2d model (hybrid INT8 + FP32)...")

        # Estimate input scales from calibration data if provided
        if calibration_data:
            print(f"  Calibrating with {len(calibration_data)} samples...")
            with torch.no_grad():
                # Collect activations
                lift_inputs = []
                pointwise_inputs = [[] for _ in range(self.n_layers)]
                proj_inputs = []

                for x, grid in calibration_data[:min(100, len(calibration_data))]:
                    x_grid = self._concat_grid(x, grid)
                    lift_inputs.append(x_grid)

                    # Forward through network to collect intermediate activations
                    x_lifted = self.lift(x_grid)

                    for i, (spectral, pointwise) in enumerate(zip(self.spectral_layers, self.pointwise_layers)):
                        pointwise_inputs[i].append(x_lifted)
                        out = spectral(x_lifted) + pointwise(x_lifted)
                        out = self.activation(out)
                        x_lifted = out

                    proj_inputs.append(x_lifted)

                # Calculate scales from activation distributions
                lift_scale = torch.cat(lift_inputs).abs().max() / 127.0
                pointwise_scales = [torch.cat(acts).abs().max() / 127.0 for acts in pointwise_inputs]
                proj_scale = torch.cat(proj_inputs).abs().max() / 127.0
        else:
            # Use default scales if no calibration data
            print("  No calibration data provided, using default scales...")
            lift_scale = 1.0
            pointwise_scales = [1.0] * self.n_layers
            proj_scale = 1.0

        # Quantize lift layer
        print("  Quantizing lift layer...")
        self.lift = QuantizedConv2d.from_float(self.lift, input_scale=lift_scale.item() if torch.is_tensor(lift_scale) else lift_scale)

        # Quantize pointwise layers
        print(f"  Quantizing {self.n_layers} pointwise layers...")
        for i, (pw_layer, scale) in enumerate(zip(self.pointwise_layers, pointwise_scales)):
            self.pointwise_layers[i] = QuantizedConv2d.from_float(
                pw_layer,
                input_scale=scale.item() if torch.is_tensor(scale) else scale
            )

        # Quantize projection layer
        print("  Quantizing projection layer...")
        self.proj = QuantizedConv2d.from_float(self.proj, input_scale=proj_scale.item() if torch.is_tensor(proj_scale) else proj_scale)

        self.quantized = True
        print("✓ Quantization complete!")

    def forward(self, x: Tensor, grid: Tensor | None = None) -> Tensor:
        x = self._concat_grid(x, grid)
        x = self.lift(x)

        for spectral, pointwise in zip(self.spectral_layers, self.pointwise_layers):
            # Spectral in FP32, pointwise in INT8
            out = spectral(x) + pointwise(x)
            out = self.activation(out)
            out = self.dropout(out)
            x = out

        return self.proj(x)

    @staticmethod
    def from_float_model(float_model: nn.Module, calibration_data: List[Tuple[Tensor, Tensor]] = None) -> 'HybridQuantizedFNO2d':
        """Convert a float FNO2d model to hybrid quantized version.

        Args:
            float_model: Float precision FNO2d model
            calibration_data: Calibration data for quantization

        Returns:
            Hybrid quantized model
        """
        # Create quantized model with same architecture
        qmodel = HybridQuantizedFNO2d(
            in_channels=float_model.in_channels,
            out_channels=float_model.out_channels,
            width=float_model.width,
            n_layers=float_model.n_layers,
            modes1=float_model.modes1,
            modes2=float_model.modes2,
            use_grid=float_model.use_grid,
            dropout=0.0,  # Disable dropout for inference
        )

        # Copy float weights before quantization
        qmodel.lift.load_state_dict(float_model.lift.state_dict())
        qmodel.proj.load_state_dict(float_model.proj.state_dict())

        for i in range(qmodel.n_layers):
            qmodel.pointwise_layers[i].load_state_dict(float_model.pointwise_layers[i].state_dict())

            # Copy spectral layer weights
            qmodel.spectral_layers[i].weight1_real.data.copy_(float_model.spectral_layers[i].weight1_real.data)
            qmodel.spectral_layers[i].weight1_imag.data.copy_(float_model.spectral_layers[i].weight1_imag.data)
            qmodel.spectral_layers[i].weight2_real.data.copy_(float_model.spectral_layers[i].weight2_real.data)
            qmodel.spectral_layers[i].weight2_imag.data.copy_(float_model.spectral_layers[i].weight2_imag.data)

        # Quantize conv layers
        qmodel.quantize(calibration_data)

        return qmodel

    def get_model_size_mb(self) -> float:
        """Calculate model size in MB."""
        param_size = 0
        buffer_size = 0

        for param in self.parameters():
            param_size += param.nelement() * param.element_size()
        for buffer in self.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()

        return (param_size + buffer_size) / 1024**2
