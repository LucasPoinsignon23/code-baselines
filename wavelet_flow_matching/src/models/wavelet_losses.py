"""
Flow-matching regression loss on the coefficients.
  "standard":   MSE over all coefficients (the finest level dominates since it is the largest)
  "level_mean": sum_l MSE_l, one MSE per level so every level has the same weight
"""

import torch
import torch.nn.functional as F
from typing import List, Callable

STRATEGIES = ("level_mean", "standard")


class WaveletLoss:
    def __init__(self,
                 level_dims: List[int],
                 level_start_indices: List[int],
                 strategy: str = "level_mean"):
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown loss strategy: {strategy!r}. Choose from {STRATEGIES}.")
        if len(level_dims) == 0:
            raise ValueError("level_dims cannot be empty")
        if len(level_dims) != len(level_start_indices):
            raise ValueError("level_dims and level_start_indices must have the same length")
        if any(dim <= 0 for dim in level_dims):
            raise ValueError("All level dimensions must be positive")

        expected_start = 0
        for i, (start_idx, dim) in enumerate(zip(level_start_indices, level_dims)):
            if start_idx != expected_start:
                raise ValueError(f"Inconsistent start index at level {i}: "
                                 f"expected {expected_start}, got {start_idx}")
            expected_start += dim

        self.level_dims = level_dims
        self.level_start_indices = level_start_indices
        self.strategy = strategy
        self.num_levels = len(level_dims)
        self.level_weights = [1.0] * self.num_levels

    def _validate_tensor_shape(self, tensor: torch.Tensor, tensor_name: str):
        if tensor.dim() != 3:
            raise ValueError(f"{tensor_name} must be 3D tensor "
                             f"[batch_size, total_coeffs_per_feature, num_features], "
                             f"got {tensor.dim()}D tensor with shape {tensor.shape}")

    def compute_loss(self,
                     target: torch.Tensor,
                     prediction: torch.Tensor) -> torch.Tensor:
        self._validate_tensor_shape(target, "target")
        self._validate_tensor_shape(prediction, "prediction")

        if self.strategy == "standard":
            return F.mse_loss(target, prediction)
        return self._compute_level_mean_loss(target, prediction)

    def _compute_level_mean_loss(self, target: torch.Tensor,
                                 prediction: torch.Tensor) -> torch.Tensor:
        num_features = target.shape[2]
        total_loss = 0.0

        for feature_idx in range(num_features):
            feature_total_loss = 0.0
            target_feature = target[:, :, feature_idx]
            pred_feature = prediction[:, :, feature_idx]

            for start_idx, dim, weight in zip(
                self.level_start_indices, self.level_dims, self.level_weights
            ):
                end_idx = start_idx + dim
                level_loss = F.mse_loss(target_feature[:, start_idx:end_idx],
                                        pred_feature[:, start_idx:end_idx])
                feature_total_loss += weight * level_loss

            total_loss += feature_total_loss

        return total_loss / num_features

    def get_level_losses(self, target: torch.Tensor,
                         prediction: torch.Tensor) -> List[torch.Tensor]:
        self._validate_tensor_shape(target, "target")
        self._validate_tensor_shape(prediction, "prediction")

        num_features = target.shape[2]
        level_losses = []

        for start_idx, dim in zip(self.level_start_indices, self.level_dims):
            end_idx = start_idx + dim
            level_loss_total = 0.0
            for feature_idx in range(num_features):
                level_loss_total += F.mse_loss(
                    target[:, start_idx:end_idx, feature_idx],
                    prediction[:, start_idx:end_idx, feature_idx])
            level_losses.append(level_loss_total / num_features)

        return level_losses

    def get_weights(self) -> List[float]:
        return self.level_weights.copy()


def get_wavelet_loss_fn(level_dims: List[int],
                        level_start_indices: List[int],
                        strategy: str = "level_mean") -> Callable:
    loss_computer = WaveletLoss(level_dims, level_start_indices, strategy)

    def loss_fn(target: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
        return loss_computer.compute_loss(target, prediction)

    loss_fn.get_level_losses = loss_computer.get_level_losses
    loss_fn.get_weights = loss_computer.get_weights
    loss_fn.loss_computer = loss_computer

    return loss_fn
