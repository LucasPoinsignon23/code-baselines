"""One loader per dataset, each returns stride-1 windows [n_windows, seq_len, n_features] and the z-score stats."""

import pandas as pd
import numpy as np
import torch
import os
from typing import Tuple

def create_sliding_windows(data: np.ndarray,
                          seq_len: int,
                          stride: int = 1,
                          normalize: bool = True) -> Tuple[np.ndarray, dict]:
    # z-score over the whole series first then cut into windows

    total_timesteps, n_features = data.shape

    if seq_len > total_timesteps:
        raise ValueError(f"seq_len ({seq_len}) cannot be larger than total timesteps ({total_timesteps})")

    norm_stats = None
    if normalize:
        data = data.astype(np.float32)

        data_mean = np.mean(data, axis=0)
        data_std = np.std(data, axis=0)

        data_std = np.where(data_std == 0, 1.0, data_std)

        norm_stats = {
            'mean': data_mean,
            'std': data_std
        }

        data = (data - data_mean) / data_std

    n_samples = (total_timesteps - seq_len) // stride + 1

    windows = []
    for i in range(n_samples):
        start_idx = i * stride
        end_idx = start_idx + seq_len

        if end_idx <= total_timesteps:
            windows.append(data[start_idx:end_idx])

    return np.array(windows), norm_stats


def load_ett_data(dataset_name: str, data_dir: str, seq_len: int = 24, normalize_data: bool = True) -> Tuple[torch.Tensor, dict]:
    ett_path = os.path.join(data_dir, "ETT-small", f"ETT{dataset_name[-2:]}.csv")
    if not os.path.exists(ett_path):
        raise FileNotFoundError(f"ETT data not found at: {ett_path}")

    df = pd.read_csv(ett_path)
    # column 0 is the timestamp
    data, norm_stats = create_sliding_windows(df.values[:, 1:], seq_len=seq_len, stride=1, normalize=normalize_data)
    data = data.astype(np.float32)
    return torch.FloatTensor(data), norm_stats


def load_exchange_rate_data(data_dir: str, seq_len: int = 24, normalize_data: bool = True) -> Tuple[torch.Tensor, dict]:
    exchange_rate_path = os.path.join(data_dir, "exchange_rate", "exchange_rate.txt")
    if not os.path.exists(exchange_rate_path):
        raise FileNotFoundError(f"Exchange rate data not found at: {exchange_rate_path}")

    df = pd.read_csv(exchange_rate_path, header=None)
    data, norm_stats = create_sliding_windows(df.values, seq_len=seq_len, stride=1, normalize=normalize_data)
    data = data.astype(np.float32)

    return torch.FloatTensor(data), norm_stats


def load_stocks_data(data_dir: str, seq_len: int = 24, normalize_data: bool = True) -> Tuple[torch.Tensor, dict]:
    stocks_path = os.path.join(data_dir, "stocks", "stock_data.csv")
    if not os.path.exists(stocks_path):
        raise FileNotFoundError(f"Stocks data not found at: {stocks_path}")

    df = pd.read_csv(stocks_path)
    data, norm_stats = create_sliding_windows(df.values, seq_len=seq_len, stride=1, normalize=normalize_data)
    data = data.astype(np.float32)

    return torch.FloatTensor(data), norm_stats


def load_eeg_data(data_dir: str, seq_len: int = 24, normalize_data: bool = True) -> Tuple[torch.Tensor, dict]:
    from scipy.io import arff

    eeg_path = os.path.join(data_dir, "EEG", "EEG_Eye_State.arff")
    if not os.path.exists(eeg_path):
        raise FileNotFoundError(f"EEG data not found at: {eeg_path}")

    eeg_data, eeg_meta = arff.loadarff(eeg_path)
    eeg_df = pd.DataFrame(eeg_data)

    # last column is the eye-state label
    data, norm_stats = create_sliding_windows(eeg_df.values[:, :-1], seq_len=seq_len, stride=1, normalize=normalize_data)
    data = data.astype(np.float32)

    return torch.FloatTensor(data), norm_stats


def load_mujoco_data(data_dir: str, seq_len: int = 24, normalize_data: bool = True) -> Tuple[torch.Tensor, dict]:
    mj_dir = os.path.join(data_dir, "mujoco")
    path = os.path.join(mj_dir, f"mujoco_{seq_len}.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"MuJoCo data not found for seq_len={seq_len}. Generate it with\n"
            f"    python generate_mujoco.py --window {seq_len}\n"
            f"which writes {path}.")

    print(f"MuJoCo: loading {path} (seq_len={seq_len})")
    arr = np.load(path).astype(np.float32)

    if arr.ndim == 2:
        data, norm_stats = create_sliding_windows(arr, seq_len=seq_len, stride=1,
                                                   normalize=normalize_data)
    elif arr.ndim == 3:
        n_traj, traj_len, n_feat = arr.shape
        if traj_len < seq_len:
            raise ValueError(f"MuJoCo trajectory length {traj_len} < seq_len {seq_len}")
        if traj_len == seq_len:
            windows = arr
        else:
            print(f"WARNING: MuJoCo rollout length {traj_len} != seq_len {seq_len}; "
                  f"re-windowing each rollout at stride 1 gives "
                  f"{n_traj * (traj_len - seq_len + 1)} OVERLAPPING windows instead of "
                  f"{n_traj} independent ones. For the canonical setting run "
                  f"`python generate_mujoco.py --window {seq_len}`.")
            windows = np.concatenate(
                [arr[:, i:i + seq_len, :] for i in range(traj_len - seq_len + 1)], axis=0)
        norm_stats = None
        if normalize_data:
            flat = windows.reshape(-1, n_feat)
            mean = flat.mean(0); std = flat.std(0); std = np.where(std == 0, 1.0, std)
            norm_stats = {"mean": mean, "std": std}
            windows = (windows - mean) / std
        data = windows
    else:
        raise ValueError(f"Unexpected MuJoCo array ndim={arr.ndim}")

    data = data.astype(np.float32)
    return torch.FloatTensor(data), norm_stats


def load_energy_data(data_dir: str, seq_len: int = 24, normalize_data: bool = True) -> Tuple[torch.Tensor, dict]:
    energy_path = os.path.join(data_dir, "energy", "energy_data.csv")
    if not os.path.exists(energy_path):
        raise FileNotFoundError(f"Energy data not found at: {energy_path}")

    df = pd.read_csv(energy_path)
    data, norm_stats = create_sliding_windows(df.values, seq_len=seq_len, stride=1, normalize=normalize_data)
    data = data.astype(np.float32)

    return torch.FloatTensor(data), norm_stats
