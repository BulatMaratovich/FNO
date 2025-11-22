import functools
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn
from torch.ao.quantization import QConfig, convert, get_default_qat_qconfig, prepare_qat
from torch.ao.quantization.quantize import get_default_qat_module_mappings
from torch.ao.nn.qat.modules.conv import Conv1d as QATConv1d
from torch.ao.quantization.fake_quantize import (
    default_fake_quant,
    default_per_channel_weight_fake_quant,
)
from torch.ao.quantization.observer import MinMaxObserver


@dataclass
class QATConfig:
    mode: str
    backend: str = "fbgemm"
    activation_bits: int = 8
    weight_bits: int = 8


def _fake_quant_with_bits(bits: int, symmetric: bool = False):
    quant_min, quant_max = (-(2 ** (bits - 1)), (2 ** (bits - 1)) - 1) if symmetric else (0, 2**bits - 1)
    dtype = torch.qint8 if symmetric else torch.quint8
    observer = functools.partial(
        MinMaxObserver,
        dtype=dtype,
        qscheme=torch.per_tensor_symmetric if symmetric else torch.per_tensor_affine,
        quant_min=quant_min,
        quant_max=quant_max,
    )
    return default_fake_quant.with_args(observer=observer)


def _per_channel_weight_fake_quant(bits: int = 8):
    quant_min = -(2 ** (bits - 1))
    quant_max = (2 ** (bits - 1)) - 1
    return default_per_channel_weight_fake_quant.with_args(
        quant_min=quant_min,
        quant_max=quant_max,
        dtype=torch.qint8,
        qscheme=torch.per_channel_symmetric,
    )


def build_qconfig(cfg: QATConfig) -> QConfig:
    torch.backends.quantized.engine = cfg.backend

    if cfg.mode == "per_tensor":
        return get_default_qat_qconfig(cfg.backend)

    if cfg.mode == "per_channel":
        base = get_default_qat_qconfig(cfg.backend)
        return QConfig(activation=base.activation, weight=default_per_channel_weight_fake_quant)

    if cfg.mode == "int4_per_tensor":
        activation = _fake_quant_with_bits(bits=cfg.activation_bits, symmetric=False)
        weight = _fake_quant_with_bits(bits=cfg.weight_bits, symmetric=True)
        return QConfig(activation=activation, weight=weight)

    if cfg.mode == "int4_per_channel":
        activation = _fake_quant_with_bits(bits=cfg.activation_bits, symmetric=False)
        weight = _per_channel_weight_fake_quant(bits=cfg.weight_bits)
        return QConfig(activation=activation, weight=weight)

    raise ValueError(f"Unsupported QAT mode: {cfg.mode}")


def prepare_fno_qat(model: nn.Module, example_inputs: Tuple[torch.Tensor], cfg: QATConfig) -> nn.Module:
    qconfig = build_qconfig(cfg)

    for module in model.modules():
        if isinstance(module, nn.Conv1d):
            module.qconfig = qconfig
        else:
            module.qconfig = None

    mapping = get_default_qat_module_mappings()
    mapping[nn.Conv1d] = QATConv1d
    model.train()
    return prepare_qat(model, mapping=mapping, inplace=False)


def convert_fno_qat(model: nn.Module) -> nn.Module:
    return convert(model.eval(), inplace=False)
