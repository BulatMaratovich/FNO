"""Data loading utilities for WaterFlood temporal FNO training."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .utils import worker_init_fn


@dataclass
class NormalizationStats:
    """Container for dataset/source/perm normalization parameters."""

    dataset_mean: torch.Tensor
    dataset_std: torch.Tensor
    source_mean: torch.Tensor
    source_std: torch.Tensor
    perm_min: torch.Tensor
    perm_max: torch.Tensor

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_mean": self.dataset_mean.tolist(),
            "dataset_std": self.dataset_std.tolist(),
            "source_mean": self.source_mean.tolist(),
            "source_std": self.source_std.tolist(),
            "perm_min": float(self.perm_min),
            "perm_max": float(self.perm_max),
        }

    @classmethod
    def from_json(cls, path: str | Path) -> "NormalizationStats":
        data = json.loads(Path(path).read_text())
        return cls(
            dataset_mean=torch.tensor(data["dataset"]["mean"], dtype=torch.float32),
            dataset_std=torch.tensor(data["dataset"]["std"], dtype=torch.float32),
            source_mean=torch.tensor(data["source"]["mean"], dtype=torch.float32),
            source_std=torch.tensor(data["source"]["std"], dtype=torch.float32),
            perm_min=torch.tensor(data["perm"]["min"], dtype=torch.float32),
            perm_max=torch.tensor(data["perm"]["max"], dtype=torch.float32),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    def normalize_dataset(self, tensor: torch.Tensor) -> torch.Tensor:
        mean = self.dataset_mean.to(tensor.device, dtype=tensor.dtype).view(-1, 1, 1)
        std = self.dataset_std.to(tensor.device, dtype=tensor.dtype).view(-1, 1, 1)
        return (tensor - mean) / std

    def denormalize_dataset(self, tensor: torch.Tensor) -> torch.Tensor:
        mean = self.dataset_mean.to(tensor.device, dtype=tensor.dtype).view(-1, 1, 1)
        std = self.dataset_std.to(tensor.device, dtype=tensor.dtype).view(-1, 1, 1)
        return tensor * std + mean

    def normalize_source(self, tensor: torch.Tensor) -> torch.Tensor:
        mean = self.source_mean.to(tensor.device, dtype=tensor.dtype).view(-1, 1, 1)
        std = self.source_std.to(tensor.device, dtype=tensor.dtype).view(-1, 1, 1)
        return (tensor - mean) / std

    def denormalize_source(self, tensor: torch.Tensor) -> torch.Tensor:
        mean = self.source_mean.to(tensor.device, dtype=tensor.dtype).view(-1, 1, 1)
        std = self.source_std.to(tensor.device, dtype=tensor.dtype).view(-1, 1, 1)
        return tensor * std + mean

    def normalize_perm(self, tensor: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        perm_min = self.perm_min.to(tensor.device, dtype=tensor.dtype)
        perm_max = self.perm_max.to(tensor.device, dtype=tensor.dtype)
        return (tensor - perm_min) / (perm_max - perm_min + eps)

    def denormalize_perm(self, tensor: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        perm_min = self.perm_min.to(tensor.device, dtype=tensor.dtype)
        perm_max = self.perm_max.to(tensor.device, dtype=tensor.dtype)
        return tensor * (perm_max - perm_min + eps) + perm_min


class WaterFloodTemporalDataset(Dataset):
    """Temporal dataset that samples target time-steps for each realisation."""

    def __init__(
        self,
        h5_path: str | Path,
        stats: NormalizationStats,
        time_range: Tuple[int, int],
        mode: str = "train",
        sample_random_time: bool = False,
        dataset_mode: str = "mgkn",
        t_in: int = 12,
    ) -> None:
        super().__init__()
        self.h5_path = Path(h5_path)
        self.stats = stats
        self.time_range = time_range
        self.mode = mode
        self.sample_random_time = sample_random_time
        self.dataset_mode = dataset_mode
        self.t_in = t_in
        self._file: Optional[h5py.File] = None

        with h5py.File(self.h5_path, "r") as handle:
            dataset_ds = handle["dataset"]
            source_ds = handle["source"]
            perm_ds = handle["perm"]
            self.total_time, self.num_realizations, _, self.height, self.width = dataset_ds.shape
            self.perm = torch.from_numpy(np.array(perm_ds[0, 0, 0], dtype=np.float32))
            self.init_state = torch.from_numpy(np.array(dataset_ds[0], dtype=np.float32))
            self.source_shape = source_ds.shape

        self.x_grid, self.y_grid = self._build_spatial_grids(self.height, self.width, device=self.perm.device)
        self.indices = self._build_indices()

    @staticmethod
    def _build_spatial_grids(height: int, width: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        xs = torch.linspace(0, 1, width, device=device)
        ys = torch.linspace(0, 1, height, device=device)
        y_grid, x_grid = torch.meshgrid(ys, xs, indexing="ij")
        return x_grid, y_grid

    def _build_indices(self) -> List[Tuple[int, int]]:
        start, end = self.time_range
        if self.sample_random_time:
            return list(range(self.num_realizations))
        indices: List[Tuple[int, int]] = []
        for realization in range(self.num_realizations):
            for t in range(start, end + 1):
                indices.append((realization, t))
        return indices

    def __len__(self) -> int:
        return len(self.indices)

    def _ensure_file(self) -> h5py.File:
        if self._file is None:
            self._file = h5py.File(self.h5_path, "r")
        return self._file

    def _select_time(self, index: int) -> Tuple[int, int]:
        if self.sample_random_time:
            realization = index
            start, end = self.time_range
            target_t = random.randint(start, end)
            return realization, target_t
        return self.indices[index]

    def _time_grid(self, t_index: int) -> torch.Tensor:
        t_norm = float(t_index) / float(self.total_time - 1)
        return torch.full((self.height, self.width), t_norm, dtype=torch.float32)

    def _fetch_slice(self, dataset: h5py.Dataset, time_idx: int, realization: int) -> torch.Tensor:
        array = np.array(dataset[time_idx, realization], dtype=np.float32)
        return torch.from_numpy(array)

    def _fetch_history(self, dataset: h5py.Dataset, time_idx: int, realization: int) -> torch.Tensor:
        start = time_idx - self.t_in
        if start < 0:
            raise ValueError(f"Requested history goes before timestep 0: t={time_idx}, t_in={self.t_in}")
        history = np.array(dataset[start:time_idx, realization], dtype=np.float32)  # [T_in, C, H, W]
        history_torch = torch.from_numpy(history)
        return history_torch.reshape(-1, self.height, self.width)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        realization, target_t = self._select_time(idx)
        handle = self._ensure_file()
        dataset_ds = handle["dataset"]
        source_ds = handle["source"]
        target = self._fetch_slice(dataset_ds, target_t, realization)
        source = self._fetch_slice(source_ds, target_t, realization)

        if self.dataset_mode == "sliding":
            history = self._fetch_history(dataset_ds, target_t, realization)
            history_norm = self.stats.normalize_dataset(history)
            source_history = np.array(source_ds[target_t - self.t_in : target_t, realization], dtype=np.float32)
            source_history_t = torch.from_numpy(source_history).reshape(self.t_in, -1, self.height, self.width)
            source_history_norm = self.stats.normalize_source(source_history_t.reshape(-1, self.height, self.width))
            base_inputs = torch.cat(
                [history_norm, source_history_norm, self.stats.normalize_perm(self.perm).unsqueeze(0)],
                dim=0,
            )
        else:
            init_state = self.init_state[realization]
            base_inputs = torch.cat(
                [
                    self.stats.normalize_source(source),
                    self.stats.normalize_perm(self.perm).unsqueeze(0),
                    self.stats.normalize_dataset(init_state),
                ],
                dim=0,
            )

        grid = torch.stack([self._time_grid(target_t), self.x_grid, self.y_grid])
        sample = {
            "x": base_inputs,
            "grid": grid,
            "y": self.stats.normalize_dataset(target),
            "t_index": target_t,
            "realization": realization,
        }
        return sample


def load_normalization_stats(stats_path: str | Path) -> NormalizationStats:
    stats = NormalizationStats.from_json(stats_path)
    return stats


def _to_tuple(value: Sequence[int] | int) -> Tuple[int, int]:
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        seq = list(value)
        if len(seq) != 2:
            raise ValueError("time_range must be a 2-element sequence [start, end].")
        return int(seq[0]), int(seq[1])
    return int(value), int(value)


def create_dataloaders(config: Dict[str, Any], seed: int = 42, stats: NormalizationStats | None = None):
    data_cfg = config["data"]
    paths_cfg = config["paths"]
    normalize_cfg = data_cfg.get("normalize", {"type": "standard", "per_channel": True})

    if normalize_cfg.get("type", "standard") != "standard":
        raise ValueError("Only standard normalization is currently supported.")

    if stats is None:
        stats = load_normalization_stats(paths_cfg["stats_path"])

    split_cfg = data_cfg.get("split", {})
    train_range = _to_tuple(split_cfg.get("train_t", (2, 24)))
    val_range = _to_tuple(split_cfg.get("val_t", (25, 36)))
    test_range = _to_tuple(split_cfg.get("test_t", (37, 37)))

    dataset_mode = data_cfg.get("mode", "mgkn")
    t_in = int(data_cfg.get("t_in", 12))

    # Convert 1-based month indexing to zero-based tensor indexing.
    train_range = (train_range[0] - 1, train_range[1] - 1)
    val_range = (val_range[0] - 1, val_range[1] - 1)
    test_range = (test_range[0] - 1, test_range[1] - 1)

    if dataset_mode == "sliding":
        train_range = (max(train_range[0], t_in), train_range[1])
        val_range = (max(val_range[0], t_in), val_range[1])
        test_range = (max(test_range[0], t_in), test_range[1])

    train_dataset = WaterFloodTemporalDataset(
        paths_cfg["dataset_path"],
        stats=stats,
        time_range=train_range,
        mode="train",
        sample_random_time=True,
        dataset_mode=dataset_mode,
        t_in=t_in,
    )
    val_dataset = WaterFloodTemporalDataset(
        paths_cfg["dataset_path"],
        stats=stats,
        time_range=val_range,
        mode="val",
        sample_random_time=False,
        dataset_mode=dataset_mode,
        t_in=t_in,
    )
    test_dataset = WaterFloodTemporalDataset(
        paths_cfg["dataset_path"],
        stats=stats,
        time_range=test_range,
        mode="test",
        sample_random_time=False,
        dataset_mode=dataset_mode,
        t_in=t_in,
    )

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=data_cfg.get("batch_size", 4),
        num_workers=data_cfg.get("num_workers", 0),
        shuffle=True,
        worker_init_fn=worker_init_fn,
        generator=g,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=data_cfg.get("batch_size", 4),
        num_workers=data_cfg.get("num_workers", 0),
        shuffle=False,
        worker_init_fn=worker_init_fn,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=data_cfg.get("batch_size", 4),
        num_workers=data_cfg.get("num_workers", 0),
        shuffle=False,
        worker_init_fn=worker_init_fn,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader, stats
