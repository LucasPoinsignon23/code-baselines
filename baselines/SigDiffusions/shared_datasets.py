"""ADDED (not in upstream SigDiffusions).

Loaders for the eight datasets shared with the Flow-Matching / WaveletDiff / FlowTS /
Diffusion-TS / FourierDiffusion repos, so all six codebases train on byte-identical
raw files:

    etth1  etth2  stocks  energy  exchange_rate  eeg  fmri  mujoco

Nothing about the pipeline changes. Each function has the signature upstream expects,
`fn(data_path, seq_len, dim) -> (N, seq_len, dim)`, and is referenced from a config's
`dataset.preprocessing_fn`, which compute_signatures resolves via importlib. The
min-max scaling, the Fourier augmentation, the log-signature transform, the diffusion
model and the inversion are all untouched upstream code.

RAW-FILE HANDLING mirrors the loaders in the other five repos exactly, so the windows
are the same arrays:
    etth1/etth2     pd.read_csv(...).values[:, 1:]     (drop the date column)
    stocks/energy   pd.read_csv(...).values
    exchange_rate   pd.read_csv(..., header=None).values
    eeg             scipy.io.arff, drop the eyeDetection label column
    fmri            scipy.io.loadmat(sim4.mat)["ts"]
    mujoco          np.load(mujoco.npy), already (n_traj, 24, 14)

WINDOWING uses stride 1, matching those repos. Note this differs from upstream's own
`chop_into_windows`, which drops the final window (`range(0, len(ts) - window_size)`)
and uses larger strides for HEPC/weather; the stride-1 convention here is what makes
the window counts line up across repos.
"""

import numpy as np
import pandas as pd


def _windows(arr: np.ndarray, seq_len: int) -> np.ndarray:
    """Stride-1 windows (N, seq_len, D). 3-D input is already trajectory-shaped."""
    if arr.ndim == 3:
        if arr.shape[1] == seq_len:
            return arr
        return np.concatenate(
            [arr[:, i : i + seq_len, :] for i in range(arr.shape[1] - seq_len + 1)],
            axis=0,
        )
    n = len(arr) - seq_len + 1
    if n <= 0:
        raise ValueError(f"seq_len={seq_len} exceeds the series length {len(arr)}.")
    return np.stack([arr[i : i + seq_len] for i in range(n)], axis=0)


def _check(data: np.ndarray, dim: int, path: str) -> np.ndarray:
    if data.shape[-1] != dim:
        raise ValueError(
            f"{path} has {data.shape[-1]} channels but the config says dim={dim}."
        )
    return data.astype(np.float32)


def load_etth1_data(data_path, seq_len, dim):
    arr = pd.read_csv(data_path).values[:, 1:].astype(np.float32)
    return _check(_windows(arr, seq_len), dim, data_path)


def load_etth2_data(data_path, seq_len, dim):
    arr = pd.read_csv(data_path).values[:, 1:].astype(np.float32)
    return _check(_windows(arr, seq_len), dim, data_path)


def load_stocks_data(data_path, seq_len, dim):
    arr = pd.read_csv(data_path).values.astype(np.float32)
    return _check(_windows(arr, seq_len), dim, data_path)


def load_energy_data(data_path, seq_len, dim):
    arr = pd.read_csv(data_path).values.astype(np.float32)
    return _check(_windows(arr, seq_len), dim, data_path)


def load_exchange_rate_data(data_path, seq_len, dim):
    arr = pd.read_csv(data_path, header=None).values.astype(np.float32)
    return _check(_windows(arr, seq_len), dim, data_path)


def load_eeg_data(data_path, seq_len, dim):
    from scipy.io import arff

    rec, _ = arff.loadarff(data_path)
    arr = pd.DataFrame(rec).values[:, :-1].astype(np.float32)
    return _check(_windows(arr, seq_len), dim, data_path)


def load_fmri_data(data_path, seq_len, dim):
    from scipy.io import loadmat

    arr = loadmat(str(data_path))["ts"].astype(np.float32)
    return _check(_windows(arr, seq_len), dim, data_path)


def load_mujoco_data(data_path, seq_len, dim):
    arr = np.load(data_path).astype(np.float32)
    return _check(_windows(arr, seq_len), dim, data_path)
