import argparse
import time
import yaml
from datetime import timedelta
from pathlib import Path

import torch
import pytorch_lightning as pl

from models import WaveletFlowMatchingTransformer
from training.inline_eval_callback import InlineEvalCallback
from data import WaveletTimeSeriesDataModule
from utils import ConfigManager, save_config

PRECISION = "32"            # "32", "16-mixed", "bf16-mixed"
GRADIENT_CLIP_VAL = 1.0

try:
    torch.set_float32_matmul_precision('medium')
    print("Enabled optimized matmul precision")
except Exception as e:
    print(f"Could not set matmul precision: {e}")
    print("Continuing with default precision...")


def apply_overrides(config, assignments):
    for item in assignments:
        if "=" not in item:
            raise ValueError(f"--set expects key.path=value, got {item!r}")
        key_path, raw = item.split("=", 1)
        keys = key_path.strip().split(".")
        node = config
        for k in keys[:-1]:
            if not isinstance(node, dict) or k not in node:
                raise KeyError(f"--set {key_path}: no such config section {k!r}")
            node = node[k]
        leaf = keys[-1]
        if not isinstance(node, dict) or leaf not in node:
            raise KeyError(f"--set {key_path}: no such config key {leaf!r}")
        value = yaml.safe_load(raw)
        print(f"  override: {key_path} = {node[leaf]!r} -> {value!r}")
        node[leaf] = value
    return config


def main():
    parser = argparse.ArgumentParser(description='Train the wavelet flow-matching model')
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
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed (overrides config)')
    parser.add_argument('--set', dest='overrides', nargs='+', default=[], metavar='KEY=VALUE',
                       help='Override any config value by dotted path, e.g. '
                            '--set wavelet.mode=periodization wavelet.learnable=true '
                            'loss.strategy=standard sampling.fm_alpha=2.0')

    args = parser.parse_args()

    config_manager = ConfigManager()
    config = config_manager.load()

    if args.dataset:
        config['dataset']['name'] = args.dataset
    if args.seq_len:
        config['dataset']['seq_len'] = args.seq_len
    if args.epochs:
        config['training']['epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.seed is not None:
        config['seed'] = args.seed
    if args.overrides:
        print("Applying command-line overrides:")
        config = apply_overrides(config, args.overrides)

    seed = int(config['seed'])
    pl.seed_everything(seed, workers=True)

    print("Starting wavelet flow-matching training")
    print(f"Dataset: {config['dataset']['name']}")
    print(f"Sequence Length: {config['dataset']['seq_len']}")
    print(f"Epochs: {config['training']['epochs']}")
    print(f"Batch Size: {config['training']['batch_size']}")
    print(f"Seed: {seed}")
    print(f"Loss: {config['loss']['strategy']}")

    print("\n" + "="*60)
    print("SETTING UP DATA MODULE")
    print("="*60)

    data_module = WaveletTimeSeriesDataModule(config=config)

    print("Data module setup complete")
    print(f"Input dimension: {data_module.get_input_dim()}")
    print(f"Dataset size: {len(data_module.dataset)}")
    print(f"Wavelet: type={data_module.wavelet_type}, levels={data_module.wavelet_info['levels']}, "
          f"mode={config['wavelet']['mode']}, learnable={config['wavelet']['learnable']}")

    print("\n" + "="*60)
    print("INITIALIZING MODEL")
    print("="*60)

    model = WaveletFlowMatchingTransformer(data_module=data_module, config=config)

    experiment_name = args.experiment_name
    experiment_dir = Path(config['paths']['output_dir']) / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    model_path = experiment_dir / "checkpoint.ckpt"

    # sample.py rebuilds the model from this file
    config_path = experiment_dir / "config.yaml"
    save_config(config, str(config_path))
    print(f"Resolved config saved to: {config_path}")

    print(f"Experiment: {experiment_name}")
    if config['training']['save_model']:
        print(f"Model checkpoint will be saved to: {model_path}")

    model.experiment_dir = experiment_dir

    print("\n" + "="*60)
    print("TRAINING MODEL")
    print("="*60)

    callbacks = []
    eval_every = int(config['training']['eval_every'])
    eval_iterations = int(config['training']['eval_iterations'])
    if eval_every > 0:
        callbacks.append(InlineEvalCallback(
            data_module    = data_module,
            experiment_dir = experiment_dir,
            eval_every     = eval_every,
            iterations     = eval_iterations,
        ))
        print(f"Inline evaluation every {eval_every} epochs "
              f"({eval_iterations} runs/metric, all four metrics) -> metrics_history.json")
    else:
        print("Inline evaluation disabled (training.eval_every = 0)")

    n_gpus = torch.cuda.device_count()
    accelerator = 'gpu' if n_gpus > 0 else 'cpu'
    strategy = 'ddp' if n_gpus > 1 else 'auto'
    print(f"Device: {accelerator} ({n_gpus} GPU(s)), strategy={strategy}, precision={PRECISION}")

    # one checkpoint at the end, no intermediate saves
    trainer = pl.Trainer(
        max_epochs=config['training']['epochs'],
        accelerator=accelerator,
        devices='auto',
        strategy=strategy,
        precision=PRECISION,
        callbacks=callbacks,
        enable_checkpointing=False,
        enable_progress_bar=False,
        log_every_n_steps=50,
        gradient_clip_val=GRADIENT_CLIP_VAL,
        detect_anomaly=False,
        gradient_clip_algorithm="norm",
        logger=False
    )

    start_time = time.time()
    trainer.fit(model, data_module)
    training_time = time.time() - start_time

    print(f"Training completed in {timedelta(seconds=training_time)}")

    if config['training']['save_model']:
        trainer.save_checkpoint(str(model_path))
        print(f"Model saved to {model_path}")

if __name__ == "__main__":
    main()
