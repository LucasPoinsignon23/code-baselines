"""
Generate samples from a trained model.
"""

import sys
import argparse
import torch
import numpy as np
import pytorch_lightning as pl
from pathlib import Path

from models import WaveletFlowMatchingTransformer
from training import FlowMatchingTrainer
from data import WaveletTimeSeriesDataModule
from utils import ConfigManager, load_config


def main():
    parser = argparse.ArgumentParser(description='Generate samples from a trained model')
    parser.add_argument('--experiment_name', type=str, required=True,
                       help='Experiment name (matches train.py experiment_name)')
    parser.add_argument('--outputs_dir', type=str, default='../outputs',
                       help='Directory containing experiment folders (default: ../outputs)')
    parser.add_argument('--num_samples', type=int, default=10000,
                       help='Number of samples to generate')
    parser.add_argument('--sample_batch_size', type=int, default=None,
                       help='Optional micro-batch size for generation (bounds GPU memory; '
                            'default: all samples in one batch)')
    parser.add_argument('--dataset', type=str, default=None,
                       help='Dataset name — ONLY used as a fallback when the experiment '
                            'has no persisted config.yaml')

    args = parser.parse_args()

    experiment_dir = Path(args.outputs_dir) / args.experiment_name
    model_path = experiment_dir / 'checkpoint.ckpt'
    config_path = experiment_dir / 'config.yaml'

    if not model_path.exists():
        print(f"Error: Model checkpoint not found at {model_path}")
        print(f"Make sure you've trained a model with --experiment_name {args.experiment_name}")
        sys.exit(1)

    if config_path.exists():
        config = load_config(str(config_path))
        print(f"Loaded persisted experiment config: {config_path}")
        if args.dataset and args.dataset != config['dataset']['name']:
            print(f"WARNING: --dataset {args.dataset} ignored; the experiment was trained "
                  f"on '{config['dataset']['name']}' (from its persisted config).")
    else:
        dataset_name = args.dataset or 'etth1'
        print(f"WARNING: no persisted config at {config_path}; rebuilding from default.yaml "
              f"with dataset '{dataset_name}'. This must match the training setup exactly.")
        config = ConfigManager().load(dataset_name=dataset_name)

    print("Generating samples from wavelet flow-matching model")
    print(f"Experiment: {args.experiment_name}")
    print(f"Dataset: {config['dataset']['name']}")
    print(f"Model: {model_path}")
    print(f"Samples: {args.num_samples}")
    print(f"Sampling: Flow Matching Euler ODE "
          f"({config['sampling']['fm_num_steps']} steps, alpha={config['sampling']['fm_alpha']})")
    seed = int(config['seed'])
    pl.seed_everything(seed, workers=True)
    print(f"Seed: {seed}")

    data_module = WaveletTimeSeriesDataModule(config=config)

    print("Loading model...")
    model = WaveletFlowMatchingTransformer.load_from_checkpoint(
        model_path,
        data_module=data_module,
        config=config,
    )
    model.eval()

    if torch.cuda.is_available():
        model = model.cuda()
        print("Model moved to GPU")
    else:
        print("No GPU found, sampling on CPU")
    print("Weights: " + ("EMA" if model._ema_shadow is not None else "raw (no EMA shadow in checkpoint)"))

    trainer_util = FlowMatchingTrainer(model)

    print(f"Generating {args.num_samples} samples...")
    with model.ema_scope():
        samples = trainer_util.generate_samples(args.num_samples,
                                                batch_size=args.sample_batch_size)

    # also under EMA: the wavelet angle is an EMA-tracked parameter
    print("Converting to time series...")
    with model.ema_scope():
        samples_ts = model.coeffs_to_timeseries(samples)

    real_samples_path = experiment_dir / "real_samples.npy"
    output_file_path = experiment_dir / "generated_samples.npy"

    np.save(real_samples_path, data_module.raw_data_tensor.numpy())
    np.save(output_file_path, samples_ts.cpu().numpy())

    print(f"Real samples saved to {real_samples_path}")
    print(f"Generated samples saved to {output_file_path}")


if __name__ == "__main__":
    main()
