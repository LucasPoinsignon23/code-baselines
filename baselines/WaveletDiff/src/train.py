import os
import sys
import argparse
import time
from datetime import timedelta
from pathlib import Path

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Timer
import numpy as np

from models import WaveletDiffusionTransformer
from training import DiffusionTrainer
from data import WaveletTimeSeriesDataModule
from utils import ConfigManager
from utils.config import save_config   # not re-exported by utils/__init__.py
from visualization import plot_tsne, plot_density, plot_series_grid, \
    align_and_minmax_scale, destandardize

# Set PyTorch precision optimization for modern GPUs
try:
    torch.set_float32_matmul_precision('medium')
    print("Enabled optimized matmul precision")
except Exception as e:
    print(f"Could not set matmul precision: {e}")
    print("Continuing with default precision...")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train WaveletDiff model')
    parser.add_argument('--experiment_name', type=str, default='default_experiment',
                       help='Experiment name/ID for organizing outputs (default: default_experiment)')
    parser.add_argument('--dataset', type=str, default=None,
                       help='Dataset name (overrides config)')
    parser.add_argument('--seq_len', type=int, default=None,
                       help='Sequence length (overrides config)')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of epochs (overrides config)')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size (overrides config)')
    parser.add_argument('--seed', type=int, default=0,
                       help='Random seed for training, post-training sampling and evaluation')
    # ---- Post-training sampling + visualisation (does not affect training) ------
    parser.add_argument('--num_samples', type=int, default=10000,
                       help='Samples generated after training (default: 10000, '
                            'matching sample.py)')
    parser.add_argument('--sampling_method', type=str, choices=['ddpm', 'ddim'], default=None,
                       help='Sampler used after training (overrides config)')
    parser.add_argument('--n_tsne', type=int, default=1000,
                       help='Windows per class embedded by t-SNE (default: 1000)')
    parser.add_argument('--tsne_iter', type=int, default=300,
                       help='t-SNE iterations (default: 300)')
    parser.add_argument('--n_plot_series', type=int, default=5,
                       help='Rows of the real-vs-generated series grid (default: 5)')
    parser.add_argument('--plot_channels', type=int, nargs='+', default=None,
                       help='Channel indices drawn in the grid (default: all)')
    parser.add_argument('--density_agg', type=str, default='pooled', choices=['pooled','mean'],
                       help="pooled = every value (strict); mean = channel-mean first, "
                            "as Diffusion-TS/FlowTS plot (much weaker)")
    parser.add_argument('--center', type=str, default='none', choices=['first', 'mean', 'none'],
                       help="Per-window level removal in the grid (default: none)")
    parser.add_argument('--share_y', type=str, default='row', choices=['row', 'all', 'none'],
                       help="y-limits of the grid (default: row)")
    parser.add_argument('--twin_scale', type=str, default='off', choices=['off', 'auto'],
                       help="'auto' moves large-magnitude channels to a right-hand axis")
    parser.add_argument('--standardized_grid', action='store_true',
                       help='Draw the grid in the standardised space, not original units')
    parser.add_argument('--no_post', action='store_true',
                       help='Skip post-training sampling and visualisation')

    args = parser.parse_args()
    
    # Load configuration
    config_manager = ConfigManager()
    
    # Determine dataset name for dataset-specific config
    dataset_name = args.dataset
    if dataset_name is None:
        # Try to load from base config first
        base_config = config_manager.load(dataset_name=None)
        dataset_name = base_config.get('dataset', {}).get('name', 'etth1')
    
    # Load configuration with dataset-specific overrides
    config = config_manager.load(dataset_name=dataset_name)
    
    # Apply command line overrides
    if args.dataset:
        config['dataset']['name'] = args.dataset
    if args.seq_len:
        config['dataset']['seq_len'] = args.seq_len
    if args.epochs:
        config['training']['epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    config['seed'] = int(args.seed)
    pl.seed_everything(config['seed'], workers=True)

    print(f"Starting WaveletDiff Training")
    print(f"Seed: {config['seed']}")
    print(f"Dataset: {config['dataset']['name']}")
    print(f"Sequence Length: {config['dataset']['seq_len']}")
    print(f"Epochs: {config['training']['epochs']}")
    print(f"Batch Size: {config['training']['batch_size']}")
    print(f"Prediction Target: {config['model']['prediction_target']}")
    print(f"Cross-level Attention: {'Enabled' if config['attention']['use_cross_level_attention'] else 'Disabled'} (cross_only)")
    print(f"Loss Strategy: coefficient_weighted (approximation_weight=2)")
    print(f"Energy Term: {'Enabled' if config['energy']['weight'] > 0 else 'Disabled'} (level_feature, absolute)")
    print(f"Noise Schedule: {config['noise']['schedule']}")
    
    # Set up data module
    print("\n" + "="*60)
    print("SETTING UP DATA MODULE")
    print("="*60)
    
    data_module = WaveletTimeSeriesDataModule(config=config)
    
    print(f"Data module setup complete")
    print(f"Input dimension: {data_module.get_input_dim()}")
    print(f"Dataset size: {len(data_module.dataset)}")
    print(f"Wavelet: {data_module.wavelet_type} with {data_module.wavelet_info['levels']} levels")

    # Get wavelet info
    wavelet_info = data_module.get_wavelet_info()
    print(f"   Wavelet levels: {wavelet_info['levels']}")
    for i, shape in enumerate(wavelet_info['coeffs_shapes']):
        print(f"     Level {i}: {shape} -> {np.prod(shape)} coefficients")
    
    # Initialize model
    print("\n" + "="*60)
    print("INITIALIZING MODEL")
    print("="*60)
    
    model = WaveletDiffusionTransformer(data_module=data_module, config=config)

    # Create experiment directories
    dataset_name = config['dataset']['name']
    
    # Create experiment folder structure
    experiment_name = getattr(args, 'experiment_name', 'default_experiment')
    experiment_dir = Path(config['paths']['output_dir']) / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    model_filename = f"checkpoint.ckpt"
    model_path = experiment_dir / model_filename
    
    print(f"Experiment: {experiment_name}")
    print(f"Model checkpoint will be saved to: {model_path}")

    # Training
    print("\n" + "="*60)
    print("TRAINING MODEL")
    print("="*60)
    
    # Setup trainer (GPU(s) if available, otherwise CPU)
    n_gpus = torch.cuda.device_count()
    print(f"Device: {'gpu' if n_gpus > 0 else 'cpu'} ({n_gpus} GPU(s))")
    trainer = pl.Trainer(
        max_epochs=config['training']['epochs'],
        accelerator='gpu' if n_gpus > 0 else 'cpu',
        devices='auto',
        strategy="ddp_find_unused_parameters_true" if n_gpus > 1 else 'auto',
        precision="32",
        callbacks=[Timer()],
        enable_checkpointing=False,
        enable_progress_bar=False,
        log_every_n_steps=50,
        gradient_clip_val=1.0,
        detect_anomaly=False,
        gradient_clip_algorithm="norm",
        logger=False
    )
    
    # Train model
    start_time = time.time()
    trainer.fit(model, data_module)
    training_time = time.time() - start_time
    
    print(f"Training completed in {timedelta(seconds=training_time)}")
    
    # Save model if requested
    if config['training']['save_model']:
        trainer.save_checkpoint(str(model_path))
        print(f"Model saved to {model_path}")

    # ------------------------------------------------------------------
    # Post-training: sample, then produce the three figures
    # ------------------------------------------------------------------
    # Rank 0 only. Under DDP every process runs this script, and sampling is i.i.d.,
    # so duplicating it would only waste GPU time. No collective op follows, so the
    # other ranks are free to exit.
    if not args.no_post and trainer.is_global_zero:
        if args.sampling_method:
            config['sampling']['method'] = args.sampling_method
        sampling_method = config['sampling']['method']
        use_ddim = (sampling_method == "ddim")

        print("\n" + "=" * 60)
        print("POST-TRAINING SAMPLING & VISUALISATION")
        print("=" * 60)

        model.eval()
        if torch.cuda.is_available():
            model = model.cuda()

        # Identical to sample.py: same DiffusionTrainer call, same sampler selection,
        # same wavelet->time-series inverse, same filenames.
        with torch.no_grad():
            trainer_util = DiffusionTrainer(model)
            print(f"Generating {args.num_samples} {sampling_method.upper()} samples...")
            samples = trainer_util.generate_samples(args.num_samples, use_ddim=use_ddim)
            print("Converting to time series...")
            samples_ts = data_module.convert_wavelet_to_timeseries(samples)

        real_samples_path = experiment_dir / "real_samples.npy"
        output_file_path = experiment_dir / f"{sampling_method}_samples.npy"
        real_data = data_module.raw_data_tensor.numpy()
        generated_data = samples_ts.cpu().numpy()
        np.save(real_samples_path, real_data)
        np.save(output_file_path, generated_data)
        # same file name as in the thesis repo, so its evaluation/evaluate.py can be pointed here
        np.save(experiment_dir / "generated_samples.npy", generated_data)
        print(f"Real samples saved to {real_samples_path}")
        print(f"Generated samples saved to {output_file_path}")

        # Persist the run config and the z-score statistics. Upstream train.py writes
        # neither; without them `python visualization.py --experiment_name <exp>` has
        # no way to recover the original data units later.
        save_config(config, str(experiment_dir / "config.yaml"))
        if getattr(data_module, "norm_stats", None) is not None:
            np.savez(experiment_dir / "norm_stats.npz",
                     mean=np.asarray(data_module.norm_stats["mean"]),
                     std=np.asarray(data_module.norm_stats["std"]))

        # Same alignment + min-max scaling as evaluation.ipynb cells 3-4, so the
        # figures and the reported metrics describe exactly the same arrays.
        real_s, gen_s, n_used = align_and_minmax_scale(real_data, generated_data, seed=42)
        print(f"After alignment / min-max scaling: {real_s.shape} ({n_used} per class)")

        plot_tsne(real_s, gen_s, experiment_dir / "tsne.png",
                  n_tsne=args.n_tsne, n_iter=args.tsne_iter, seed=42)
        plot_density(real_s, gen_s, experiment_dir / "probability_density.png",
                     agg=args.density_agg, seed=42)

        ns = None if args.standardized_grid else getattr(data_module, "norm_stats", None)
        plot_series_grid(destandardize(real_data, ns), destandardize(generated_data, ns),
                         experiment_dir / "samples_grid.png",
                         n_series=args.n_plot_series, channels=args.plot_channels,
                         center=args.center, share_y=args.share_y,
                         twin_scale=args.twin_scale, seed=42)

if __name__ == "__main__":
    main()
