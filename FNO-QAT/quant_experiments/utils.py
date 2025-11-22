"""Utility helpers for config loading, logging, and training support."""

from __future__ import annotations

import json
import logging
import os
import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

LOGGER = logging.getLogger("fno_qat")


def configure_logging(level: int = logging.INFO) -> None:
    """Configure a simple logging setup."""
    if logging.getLogger().handlers:
        return
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(message)s")


def deep_update(target: Dict[str, Any], overrides: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``overrides`` into ``target``."""
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(target.get(key), Mapping):
            target[key] = deep_update(dict(target[key]), value)
        else:
            target[key] = value
    return target


def _resolve_config_path(base_path: Path, candidate: Optional[str]) -> Optional[Path]:
    if not candidate:
        return None
    candidate_path = Path(candidate)
    if not candidate_path.is_absolute():
        candidate_path = (base_path.parent / candidate_path).resolve()
    return candidate_path


def load_yaml_file(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a mapping at the top level.")
    return data


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load a YAML config with optional ``base_config`` / ``model_config`` indirection."""

    def _load(path: Path, stack: Optional[List[Path]] = None) -> Dict[str, Any]:
        stack = stack or []
        if path in stack:
            raise RuntimeError(f"Circular config dependency detected: {stack + [path]}")
        data = load_yaml_file(path)
        merged: Dict[str, Any] = {}

        base_cfg = _resolve_config_path(path, data.get("base_config"))
        if base_cfg:
            merged = deep_update(merged, _load(base_cfg, stack + [path]))

        model_cfg = _resolve_config_path(path, data.get("model_config"))
        if model_cfg:
            merged = deep_update(merged, _load(model_cfg, stack + [path]))

        current = {k: v for k, v in data.items() if k not in {"base_config", "model_config"}}
        merged = deep_update(merged, current)

        merged.setdefault("_metadata", {})
        merged["_metadata"]["loaded_from"] = str(path)
        return merged

    return _load(Path(config_path).resolve())


def ensure_dir(path: str | Path, create: bool = True) -> Path:
    """Ensure a directory exists and return it."""
    path_obj = Path(path)
    if create:
        path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def save_json(data: Mapping[str, Any], path: str | Path) -> None:
    """Serialize data to JSON."""
    path_obj = Path(path)
    ensure_dir(path_obj.parent)
    with path_obj.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)


def set_random_seeds(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def count_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    """Return (total, trainable) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def move_batch_to_device(batch: Mapping[str, Any], device: torch.device) -> Dict[str, Any]:
    """Move every tensor in a nested mapping to ``device``."""
    moved: Dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device)
        elif isinstance(value, Mapping):
            moved[key] = move_batch_to_device(value, device)
        elif isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
            moved[key] = [item.to(device) if torch.is_tensor(item) else item for item in value]
        else:
            moved[key] = value
    return moved


def detach_tensors(batch: Mapping[str, Any]) -> Dict[str, Any]:
    """Detach tensors to CPU for logging/serialization."""
    detached: Dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            detached[key] = value.detach().cpu()
        elif isinstance(value, Mapping):
            detached[key] = detach_tensors(value)
        elif isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
            detached[key] = [
                item.detach().cpu() if torch.is_tensor(item) else item for item in value
            ]
        else:
            detached[key] = value
    return detached


def gather_quantizable_layers(
    model: torch.nn.Module,
    quantize_embedding: bool = False,
) -> List[Tuple[str, torch.nn.Module]]:
    """Return list of (qualified_name, module) pairs that should be quantized.

    For generic models we select all Linear / Conv{1,2,3} / (optionally) Embedding
    modules. For architectures that expose a ``quantizable_modules()`` method
    (e.g., FNO2d), we respect that contract and *only* consider modules returned
    there. This allows, for example, keeping spectral/FFT blocks in full
    precision while quantizing lift / pointwise / projection convolutions or
    MLP cores.
    """
    from torch import nn

    target_types = [nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d]
    if quantize_embedding:
        target_types.append(nn.Embedding)

    allowed: List[torch.nn.Module] | None = None
    if hasattr(model, "quantizable_modules") and callable(getattr(model, "quantizable_modules")):
        try:
            # quantizable_modules may return an iterable of modules; we map by identity.
            allowed_list = list(model.quantizable_modules())  # type: ignore[call-arg]
            allowed = allowed_list
        except Exception:
            allowed = None

    matches: List[Tuple[str, torch.nn.Module]] = []
    for name, module in model.named_modules():
        if allowed is not None and module not in allowed:
            continue
        if isinstance(module, tuple(target_types)):
            matches.append((name, module))
    return matches


def replace_module(root: torch.nn.Module, name: str, new_module: torch.nn.Module) -> None:
    """Replace a child module referenced by ``name`` with ``new_module``."""
    components = name.split(".")
    parent = root
    for comp in components[:-1]:
        parent = getattr(parent, comp)
    setattr(parent, components[-1], new_module)


def worker_init_fn(worker_id: int) -> None:
    """Ensure each DataLoader worker has a unique seed."""
    seed = (os.getpid() + worker_id) % 2**32
    random.seed(seed)
    np.random.seed(seed)


@dataclass
class RunningAverage:
    value: float = 0.0
    sum: float = 0.0
    count: int = 0

    def update(self, val: float, n: int = 1) -> None:
        self.sum += val * n
        self.count += n
        self.value = self.sum / max(self.count, 1)
