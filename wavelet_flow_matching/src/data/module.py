"""Loads a dataset as stride-1 windows and decomposes every window into wavelet coefficients."""

import pytorch_lightning as pl
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import torch
import pywt
import os

from .loaders import (
    load_ett_data, load_exchange_rate_data,
    load_stocks_data, load_eeg_data, load_mujoco_data, load_energy_data
)


NUM_WORKERS = min(4, os.cpu_count() or 1)


class WaveletTimeSeriesDataModule(pl.LightningDataModule):
    def __init__(self, config=None, data_tensor: torch.Tensor = None, **kwargs):
        super().__init__()

        if config is None:
            raise ValueError("WaveletTimeSeriesDataModule requires 'config' to be provided.")

        self.dataset_name = config['dataset']['name']
        self.seq_len = config['dataset']['seq_len']
        self.batch_size = config['training']['batch_size']
        self.num_workers = NUM_WORKERS
        self.data_dir = config['data']['data_dir']
        self.wavelet_type = config['wavelet']['type']
        self.num_levels = config['wavelet']['levels']
        self.normalize_data = config['data']['normalize_data']
        self.mode = config['wavelet'].get('mode', kwargs.get('mode', 'symmetric'))

        # if the wavelet is learnable the model does the DWT itself, so the dataset stays in the time domain
        self.learnable_wavelet = bool(config['wavelet'].get('learnable', False))

        self.standardize_levels = bool(config['wavelet'].get('standardize_levels', False))
        if self.standardize_levels and self.learnable_wavelet:
            raise ValueError("wavelet.standardize_levels=true requires wavelet.learnable=false: "
                             "the learnable lattice DWT runs inside the model on raw signals, "
                             "so the data module's coefficient scaling would never be applied.")
        # per-coefficient divisor, None when standardization is off
        self.level_scale = None

        if data_tensor is not None:
            self.raw_data_tensor, self.norm_stats = data_tensor, None
        elif self.dataset_name is not None:
            self.raw_data_tensor, self.norm_stats = self._load_dataset(self.dataset_name, seq_len=self.seq_len, normalize_data=self.normalize_data)
        else:
            raise ValueError("Either dataset_name or data_tensor must be provided")

        print("Raw Data Tensor Shape:", self.raw_data_tensor.shape)

        self.data_tensor, self.wavelet_info = self._convert_to_wavelet_coefficients()

        if self.learnable_wavelet:
            self.dataset = TensorDataset(self.raw_data_tensor)
            print(f"[wavelet] learnable=True -> serving RAW signals {tuple(self.raw_data_tensor.shape)}; "
                  f"differentiable {self.wavelet_type}-initialized lattice DWT will run inside the model")
        else:
            self.dataset = TensorDataset(self.data_tensor)

        print(f"Converted {self.raw_data_tensor.shape} time series to {self.data_tensor.shape} wavelet coefficients")
        print(f"Wavelet: {self.wavelet_type}, Levels: {self.wavelet_info['levels']}, "
              f"Level standardization: "
              + ("ON" if self.standardize_levels else "OFF"))

    def _load_dataset(self, dataset_name: str, seq_len: int, normalize_data: bool = True) -> torch.Tensor:
        dataset_name = dataset_name.lower()

        if dataset_name.startswith("ett"):
            raw_data, norm_stats = load_ett_data(dataset_name, self.data_dir, seq_len=seq_len, normalize_data=normalize_data)
        elif dataset_name == "exchange_rate":
            raw_data, norm_stats = load_exchange_rate_data(self.data_dir, seq_len=seq_len, normalize_data=normalize_data)
        elif dataset_name == "stocks":
            raw_data, norm_stats = load_stocks_data(self.data_dir, seq_len=seq_len, normalize_data=normalize_data)
        elif dataset_name == "eeg":
            raw_data, norm_stats = load_eeg_data(self.data_dir, seq_len=seq_len, normalize_data=normalize_data)
        elif dataset_name == "mujoco":
            raw_data, norm_stats = load_mujoco_data(self.data_dir, seq_len=seq_len, normalize_data=normalize_data)
        elif dataset_name == "energy":
            raw_data, norm_stats = load_energy_data(self.data_dir, seq_len=seq_len, normalize_data=normalize_data)
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        return raw_data, norm_stats

    def _convert_to_wavelet_coefficients(self) -> tuple[torch.Tensor, dict]:
        # output [n_samples, total_coeffs, n_features], coefficients ordered as [cA_L, cD_L, ... , cD_1]
        raw_data = self.raw_data_tensor.numpy()
        n_samples, seq_len, n_features = raw_data.shape

        if self.wavelet_type == "auto":
            if seq_len <= 32:
                self.wavelet_type = 'db2'
            elif seq_len <= 64:
                self.wavelet_type = 'db4'
            elif seq_len <= 128:
                self.wavelet_type = 'db6'
            else:
                self.wavelet_type = 'db8'

        if self.num_levels == "auto":
            self.num_levels = int(np.clip(pywt.dwt_max_level(seq_len, self.wavelet_type), 3, 7))

        print(f"Converting to wavelet coefficients with {self.num_levels} levels...")

        sample_signal = raw_data[0, :, 0]
        sample_coeffs = pywt.wavedec(sample_signal, self.wavelet_type, level=self.num_levels, mode=self.mode)
        coeffs_shapes = [c.shape for c in sample_coeffs]
        level_dims = [np.prod(shape) for shape in coeffs_shapes]
        total_coeffs_per_feature = sum(level_dims)

        print(f"Total coefficients per feature: {total_coeffs_per_feature}")

        coeffs_all = pywt.wavedec(raw_data, self.wavelet_type, level=self.num_levels,
                                  mode=self.mode, axis=1)
        wavelet_coeffs = np.concatenate(coeffs_all, axis=1)

        level_start_indices = [0] + list(np.cumsum(level_dims[:-1]))

        level_sigmas = None
        if self.standardize_levels:
            self.level_scale = self._compute_level_scale(
                wavelet_coeffs, level_dims, level_start_indices)
            wavelet_coeffs = wavelet_coeffs / self.level_scale
            level_sigmas = [float(self.level_scale[0, s, 0]) for s in level_start_indices]

        wavelet_tensor = torch.FloatTensor(wavelet_coeffs)

        wavelet_info = {
            'levels': self.num_levels,
            'coeffs_shapes': coeffs_shapes,
            'level_dims': level_dims,
            'level_start_indices': level_start_indices,
            'n_features': n_features,
            'original_shape': (n_samples, seq_len, n_features),
            'wavelet_shape': wavelet_tensor.shape,
            'wavelet_type': self.wavelet_type,
            'mode': self.mode,
            'total_coeffs_per_feature': total_coeffs_per_feature,
            'standardize_levels': self.standardize_levels,
            'level_sigmas': level_sigmas,
        }

        return wavelet_tensor, wavelet_info

    def _compute_level_scale(self, wavelet_coeffs, level_dims, level_start_indices) -> np.ndarray:
        scale = np.ones((1, wavelet_coeffs.shape[1], 1), dtype=np.float64)

        print("Standardizing wavelet levels to unit variance:")
        for l, (s, d) in enumerate(zip(level_start_indices, level_dims)):
            sigma = wavelet_coeffs[:, s:s + d, :].std()
            if sigma <= 0:
                sigma = 1.0
            scale[0, s:s + d, 0] = sigma
            print(f"  Level {l}: dim={d:4d}  sigma={sigma:.4f}")

        return scale

    def convert_wavelet_to_timeseries(self, wavelet_coeffs: torch.Tensor) -> torch.Tensor:
        # [n_samples, total_coeffs, n_features] to [n_samples, seq_len, n_features]
        if isinstance(wavelet_coeffs, torch.Tensor):
            wavelet_coeffs = wavelet_coeffs.detach().cpu().numpy()

        n_samples, n_level_dim, n_features = wavelet_coeffs.shape
        coeffs_shapes = self.wavelet_info['coeffs_shapes']
        level_dims = self.wavelet_info['level_dims']
        level_start_indices = self.wavelet_info['level_start_indices']
        original_seq_len = self.wavelet_info['original_shape'][1]

        expected_n_features = self.wavelet_info['n_features']
        expected_n_level_dim = self.wavelet_info['total_coeffs_per_feature']

        if n_features != expected_n_features:
            raise ValueError(f"Feature dimension mismatch: expected {expected_n_features}, got {n_features}")
        if n_level_dim != expected_n_level_dim:
            raise ValueError(f"Level dimension mismatch: expected {expected_n_level_dim}, got {n_level_dim}")

        if self.level_scale is not None:
            wavelet_coeffs = wavelet_coeffs * self.level_scale

        reconstructed_signals = []

        for sample_idx in range(n_samples):
            sample_features = []

            for feature_idx in range(n_features):
                coeffs_flat = wavelet_coeffs[sample_idx, :, feature_idx]

                coeffs = []
                for level_idx, (shape, dim, start_idx) in enumerate(zip(coeffs_shapes, level_dims, level_start_indices)):
                    end_idx = start_idx + dim
                    coeff = coeffs_flat[start_idx:end_idx].reshape(shape)
                    coeffs.append(coeff)

                reconstructed = pywt.waverec(coeffs, self.wavelet_type, mode=self.mode)

                if len(reconstructed) > original_seq_len:
                    reconstructed = reconstructed[:original_seq_len]
                elif len(reconstructed) < original_seq_len:
                    pad_length = original_seq_len - len(reconstructed)
                    reconstructed = np.pad(reconstructed, (0, pad_length), mode='constant', constant_values=0)

                sample_features.append(reconstructed)

            sample_reconstructed = np.stack(sample_features, axis=1)
            reconstructed_signals.append(sample_reconstructed)

        return torch.FloatTensor(np.stack(reconstructed_signals))

    def get_input_dim(self) -> int:
        return self.data_tensor.shape[1]

    def get_wavelet_info(self) -> dict:
        return self.wavelet_info

    def train_dataloader(self):
        return DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available()
        )
