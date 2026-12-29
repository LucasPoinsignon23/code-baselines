"""ADDED (not in upstream FourierDiffusion).

Exposes the eight datasets shared with the Flow-Matching / WaveletDiff / FlowTS /
Diffusion-TS repos, so all five codebases train on byte-identical raw files:

    etth1  etth2  stocks  energy  exchange_rate  eeg  fmri  mujoco

Nothing about training changes. This class only produces X_train / X_test tensors of
shape (N, seq_len, n_channels) in RAW data units; everything downstream -- the
optional `dft`, the `standardize` flag, the DiffusionDataset, the sampler -- is
upstream code, untouched.

RAW-FILE HANDLING mirrors the loaders in the other four repos exactly, so the windows
are the same arrays:
    etth1/etth2     pd.read_csv(...).values[:, 1:]     (drop the date column)
    stocks/energy   pd.read_csv(...).values
    exchange_rate   pd.read_csv(..., header=None).values
    eeg             scipy.io.arff, drop the eyeDetection label column
    fmri            scipy.io.loadmat(sim4.mat)["ts"]
    mujoco          np.load(mujoco.npy), already (n_traj, 24, 14)

WINDOWING: stride-1 sliding windows of length `seq_len` (24, as in the other repos).
MuJoCo is already windowed and is used as-is when its length matches.

TRAIN/TEST SPLIT: upstream Datamodule requires both. The other four repos train on
every window and have no split, so there is no split to copy; a random
`test_fraction` (default 0.1) split under `random_seed` is used here. X_train is what
the visualisation compares against, matching those repos' "real" arrays up to that
held-out fraction.

NOTE ON STANDARDISATION: this class deliberately does NOT standardise. Upstream
DiffusionDataset does it per (time, channel) position from X_ref statistics, which is
not the global per-feature z-score the other repos use. Standardising here would
apply it twice. `samples.pt` is written back in raw units by SamplingRunner.sample,
so the figures compare raw against raw.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from fdiff.dataloaders.datamodules import Datamodule

_SPECS: dict[str, str] = {
    "etth1": "ETTh1.csv",
    "etth2": "ETTh2.csv",
    "stocks": "stock_data.csv",
    "energy": "energy_data.csv",
    "exchange_rate": "exchange_rate.txt",
    "eeg": "EEG_Eye_State.arff",
    "fmri": "sim4.mat",
    "mujoco": "mujoco.npy",
}


def read_raw_series(name: str, raw_dir: Path) -> np.ndarray:
    """Raw array for `name`: (timesteps, n_channels), or (n_traj, T, D) for mujoco."""
    name = name.lower()
    if name not in _SPECS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {sorted(_SPECS)}.")
    path = raw_dir / _SPECS[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Place the shared raw files in {raw_dir}.")

    if name in ("etth1", "etth2"):
        return pd.read_csv(path).values[:, 1:].astype(np.float32)
    if name in ("stocks", "energy"):
        return pd.read_csv(path).values.astype(np.float32)
    if name == "exchange_rate":
        return pd.read_csv(path, header=None).values.astype(np.float32)
    if name == "eeg":
        from scipy.io import arff

        rec, _ = arff.loadarff(path)
        return pd.DataFrame(rec).values[:, :-1].astype(np.float32)
    if name == "fmri":
        from scipy.io import loadmat

        return loadmat(str(path))["ts"].astype(np.float32)
    return np.load(path).astype(np.float32)  # mujoco


def sliding_windows(arr: np.ndarray, seq_len: int) -> np.ndarray:
    """Stride-1 windows (N, seq_len, D). 3-D input is already trajectory-shaped."""
    if arr.ndim == 3:
        if arr.shape[1] == seq_len:
            return arr
        return np.concatenate(
            [arr[:, i : i + seq_len, :] for i in range(arr.shape[1] - seq_len + 1)], axis=0
        )
    n = len(arr) - seq_len + 1
    if n <= 0:
        raise ValueError(f"seq_len={seq_len} exceeds the series length {len(arr)}.")
    return np.stack([arr[i : i + seq_len] for i in range(n)], axis=0)


class SharedDatamodule(Datamodule):
    """Datamodule for the eight datasets shared across the five repos."""

    def __init__(
        self,
        name: str = "etth1",
        data_dir: Path | str = Path.cwd() / "data",
        raw_dir: Optional[Path | str] = None,
        seq_len: int = 24,
        test_fraction: float = 0.1,
        random_seed: int = 42,
        batch_size: int = 64,
        fourier_transform: bool = False,
        standardize: bool = False,
    ) -> None:
        self._name = name.lower()
        super().__init__(
            data_dir=data_dir,
            random_seed=random_seed,
            batch_size=batch_size,
            fourier_transform=fourier_transform,
            standardize=standardize,
        )
        # self.data_dir is <data_dir>/<dataset_name>; the shared raw files live in
        # <data_dir>/raw so all eight datasets share one folder.
        self.raw_dir = Path(raw_dir) if raw_dir is not None else Path(data_dir) / "raw"
        self.seq_len = seq_len
        self.test_fraction = test_fraction

    @property
    def dataset_name(self) -> str:
        return self._name

    def download_data(self) -> None:
        """Nothing to download: the raw files ship with the repo."""
        logging.info(
            f"{self.dataset_name}: using the shared raw file in {self.raw_dir}; "
            f"no download needed."
        )

    def setup(self, stage: str = "fit") -> None:
        windows = sliding_windows(read_raw_series(self.dataset_name, self.raw_dir), self.seq_len)
        X = torch.from_numpy(np.ascontiguousarray(windows)).float()

        g = torch.Generator().manual_seed(self.random_seed)
        perm = torch.randperm(len(X), generator=g)
        n_test = max(1, int(round(self.test_fraction * len(X))))
        self.X_test = X[perm[:n_test]]
        self.X_train = X[perm[n_test:]]
        self.y_train = None
        self.y_test = None

        logging.info(
            f"{self.dataset_name}: {len(X)} windows of shape "
            f"({self.seq_len}, {X.size(2)}) -> train {len(self.X_train)}, "
            f"test {len(self.X_test)}"
        )
