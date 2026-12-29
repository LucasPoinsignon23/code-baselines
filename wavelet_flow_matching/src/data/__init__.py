"""
Data loading for wavelet flow matching.
"""

from .module import WaveletTimeSeriesDataModule
from .loaders import (
    load_ett_data, load_exchange_rate_data,
    load_stocks_data, load_eeg_data, load_mujoco_data, load_energy_data
)

__all__ = [
    'WaveletTimeSeriesDataModule',
    'load_ett_data', 'load_exchange_rate_data',
    'load_stocks_data', 'load_eeg_data', 'load_mujoco_data', 'load_energy_data'
]
