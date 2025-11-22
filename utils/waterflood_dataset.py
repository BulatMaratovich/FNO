import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def _as_tensor(data, dtype=torch.float32):
    if isinstance(data, torch.Tensor):
        return data.to(dtype=dtype)
    return torch.as_tensor(data, dtype=dtype)


def _load_stats(stats: Optional[Dict]) -> Optional[Dict[str, torch.Tensor]]:
    if stats is None:
        return None

    parsed = {}
    for key, values in stats.items():
        if key in {"dataset", "source"} and "mean" in values and "std" in values:
            parsed[key] = {
                "mean": _as_tensor(values["mean"]).view(-1, 1, 1, 1),
                "std": _as_tensor(values["std"]).view(-1, 1, 1, 1),
            }
        else:
            parsed[key] = values

    return parsed


class WaterFloodDataset(Dataset):
    """Lazy dataset wrapper over the cleaned water-flooding HDF5 dump.

    Every sample corresponds to a single reservoir simulation trajectory and returns
    a dict with two tensors:

    - ``inputs``: concatenated conditioning channels of shape
      ``[n_in_channels, T, X, Y]`` containing:
        * 3 coordinate grids (t, x, y) normalised to [0, 1]
        * 1 injection/production source field channel (standardised)
        * 1 permeability channel (static, broadcast over time)
        * 2 initial state channels (same scaling as ``targets``)
    - ``targets``: full spatio-temporal saturation fields of shape
      ``[2, T, X, Y]`` (standardised if stats are provided)

    Parameters
    ----------
    h5_path:
        Path to ``cleaned_data_on_off_2.hdf5``.
    indices:
        Iterable of sample indices to expose. Defaults to all simulations.
    stats:
        Optional dict with per-channel ``mean`` and ``std`` for ``dataset`` and
        ``source`` entries (see ``data/cleaned_data_on_off_2_stats.json``).
    cache_permeability:
        Cache the permeability field in memory once, as it is shared by all samples.
    """

    def __init__(
        self,
        h5_path: Path,
        indices: Optional[Sequence[int]] = None,
        stats: Optional[Dict] = None,
        cache_permeability: bool = True,
    ):
        self.path = Path(h5_path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)

        self._file = None
        self._sat_ds = None
        self._src_ds = None

        with h5py.File(self.path, "r") as f:
            dataset = f["dataset"]
            self.n_time, self.n_total, self.n_targets, self.nx, self.ny = dataset.shape

            if cache_permeability:
                perm_np = np.asarray(f["perm"][0, 0, 0], dtype=np.float32)
                perm = torch.from_numpy(perm_np).unsqueeze(0)  # [1, X, Y]
                self._perm = perm.unsqueeze(1).repeat(1, self.n_time, 1, 1)
            else:
                self._perm = None

        self.indices = (
            np.asarray(indices, dtype=np.int64)
            if indices is not None
            else np.arange(self.n_total, dtype=np.int64)
        )

        stats_dict = None
        if isinstance(stats, (str, Path)):
            stats_dict = json.loads(Path(stats).read_text())
        elif isinstance(stats, dict):
            stats_dict = stats

        self.stats = _load_stats(stats_dict)

        # Build coordinate grid once.
        t = torch.linspace(0.0, 1.0, self.n_time)
        x = torch.linspace(0.0, 1.0, self.nx)
        y = torch.linspace(0.0, 1.0, self.ny)
        grid_t, grid_x, grid_y = torch.meshgrid(t, x, y, indexing="ij")
        self._grid = torch.stack([grid_t, grid_x, grid_y], dim=0)  # [3, T, X, Y]

    def __len__(self) -> int:
        return self.indices.shape[0]

    # The dataset keeps h5py handle per worker process to avoid cross-process sharing.
    def _ensure_open(self):
        if self._file is None:
            self._file = h5py.File(self.path, "r")
            self._sat_ds = self._file["dataset"]
            self._src_ds = self._file["source"]

    def __getitem__(self, idx: int):
        self._ensure_open()

        sample_idx = int(self.indices[idx])

        sat_np = np.asarray(self._sat_ds[:, sample_idx], dtype=np.float32)  # [T, 2, X, Y]
        src_np = np.asarray(self._src_ds[:, sample_idx], dtype=np.float32)  # [T, 1, X, Y]

        sat = torch.from_numpy(sat_np).permute(1, 0, 2, 3)  # [2, T, X, Y]
        src = torch.from_numpy(src_np).permute(1, 0, 2, 3)  # [1, T, X, Y]

        if self.stats is not None:
            sat = self._standardise(
                sat, self.stats["dataset"]["mean"], self.stats["dataset"]["std"]
            )
            src = self._standardise(
                src, self.stats["source"]["mean"], self.stats["source"]["std"]
            )

        init_state = sat[:, :1, ...].repeat(1, self.n_time, 1, 1)

        if self._perm is None:
            perm_np = np.asarray(self._file["perm"][0, 0, 0], dtype=np.float32)
            perm = torch.from_numpy(perm_np).unsqueeze(0).unsqueeze(1).repeat(
                1, self.n_time, 1, 1
            )
        else:
            perm = self._perm

        inputs = torch.cat([self._grid, src, perm, init_state], dim=0)

        return {
            "inputs": inputs,
            "targets": sat,
        }

    @staticmethod
    def _standardise(
        tensor: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
    ) -> torch.Tensor:
        return (tensor - mean) / (std + 1e-6)

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None
            self._sat_ds = None
            self._src_ds = None

    def __del__(self):
        self.close()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None
        state["_sat_ds"] = None
        state["_src_ds"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
