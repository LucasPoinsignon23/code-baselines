"""MuJoCo dataset backed by a pre-generated .npy file.

ADDED (not in upstream FlowTS). Utils/Data_utils/mujoco_dataset.MuJoCoDataset calls
dm_control to regenerate hopper trajectories at import time, which (a) requires the
DeepMind Control Suite and (b) produces a different array from the one the
Flow-Matching / WaveletDiff repos use. This class reads that exact array instead, so
all three codebases see identical MuJoCo data.

Everything downstream of `self.samples` — the MinMaxScaler, the optional
normalize_to_neg_one_to_one, the train/test split, the ground-truth .npy dumps, the
masking — is copied from MuJoCoDataset so the two behave identically apart from where
the raw trajectories come from.
"""

import os

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset

from Models.interpretable_diffusion.model_utils import (
    normalize_to_neg_one_to_one,
    unnormalize_to_zero_to_one,
)
from Utils.masking_utils import noise_mask


class MuJoCoNpyDataset(Dataset):
    def __init__(
        self,
        data_root="./Data/datasets/mujoco.npy",
        window=24,
        dim=14,
        name="mujoco",
        proportion=1.0,
        save2npy=True,
        neg_one_to_one=True,
        seed=123,
        scalar=None,
        period="train",
        output_dir="./OUTPUT",
        predict_length=None,
        missing_ratio=None,
        style="separate",
        distribution="geometric",
        mean_mask_length=3,
    ):
        super(MuJoCoNpyDataset, self).__init__()
        assert period in ["train", "test"], "period must be train or test."
        if period == "train":
            assert ~(predict_length is not None or missing_ratio is not None), ""

        self.name = name
        self.window, self.var_num = window, dim
        self.auto_norm = neg_one_to_one
        self.dir = os.path.join(output_dir, "samples")
        os.makedirs(self.dir, exist_ok=True)
        self.pred_len, self.missing_ratio = predict_length, missing_ratio
        self.style, self.distribution = style, distribution
        self.mean_mask_length = mean_mask_length

        self.rawdata, self.scaler = self.read_data(data_root, window, dim)
        if scalar is not None:
            self.scaler = scalar

        self.period, self.save2npy = period, save2npy
        self.samples = self.normalize(self.rawdata)
        self.sample_num = self.samples.shape[0]

        if save2npy:
            np.save(os.path.join(self.dir, f"{name}_ground_truth_{window}_train.npy"),
                    self.unnormalize(self.samples))
            truth = (unnormalize_to_zero_to_one(self.samples) if self.auto_norm
                     else self.samples)
            np.save(os.path.join(self.dir, f"{name}_norm_truth_{window}_train.npy"), truth)

        if period == "test":
            if missing_ratio is not None:
                self.masking = self.mask_data(seed)
            elif predict_length is not None:
                masks = np.ones(self.samples.shape)
                masks[:, -predict_length:, :] = 0
                self.masking = masks.astype(bool)
            else:
                raise NotImplementedError()

    @staticmethod
    def read_data(filepath, window, dim):
        """Load (n_traj, traj_len, dim) trajectories and cut them into `window` windows.

        A 2-D file is treated as a single long series. When traj_len == window the
        trajectories are already the right length and are used as-is, which is the
        case for the (10000, 24, 14) array shared with the other repos.
        """
        arr = np.load(filepath).astype(np.float32)
        if arr.ndim == 2:
            n = arr.shape[0] - window + 1
            arr = np.stack([arr[i:i + window] for i in range(n)], axis=0)
        elif arr.shape[1] != window:
            n_traj, traj_len, n_feat = arr.shape
            arr = np.concatenate(
                [arr[:, i:i + window, :] for i in range(traj_len - window + 1)], axis=0)
        assert arr.shape[-1] == dim, (
            f"{filepath} has {arr.shape[-1]} features but the config says dim={dim}")

        scaler = MinMaxScaler().fit(arr.reshape(-1, arr.shape[-1]))
        return arr, scaler

    def normalize(self, rawdata):
        data = self.scaler.transform(rawdata.reshape(-1, self.var_num))
        if self.auto_norm:
            data = normalize_to_neg_one_to_one(data)
        return data.reshape(-1, self.window, self.var_num)

    def unnormalize(self, sq):
        d = sq.reshape(-1, self.var_num)
        if self.auto_norm:
            d = unnormalize_to_zero_to_one(d)
        return self.scaler.inverse_transform(d).reshape(-1, self.window, self.var_num)

    def mask_data(self, seed=2023):
        masks = np.ones_like(self.samples)
        st0 = np.random.get_state()
        np.random.seed(seed)
        for idx in range(self.samples.shape[0]):
            masks[idx, :, :] = noise_mask(self.samples[idx, :, :], self.missing_ratio,
                                          self.mean_mask_length, self.style,
                                          self.distribution)
        if self.save2npy:
            np.save(os.path.join(self.dir, f"{self.name}_masking_{self.window}.npy"), masks)
        np.random.set_state(st0)
        return masks.astype(bool)

    def __getitem__(self, ind):
        if self.period == "test":
            x = self.samples[ind, :, :]
            m = self.masking[ind, :, :]
            return torch.from_numpy(x).float(), torch.from_numpy(m)
        x = self.samples[ind, :, :]
        return torch.from_numpy(x).float()

    def __len__(self):
        return self.sample_num
