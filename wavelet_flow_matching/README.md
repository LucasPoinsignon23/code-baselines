# Wavelet Flow Matching for Time Series

Unconditional generation of multivariate time series by flow matching on multilevel
wavelet coefficients, with a channel-token transformer as velocity network.

## Install

```bash
conda create -n fmwavelet python=3.13
conda activate fmwavelet
pip install -r requirements.txt
```

`mujoco` and `dm_control` are only needed to regenerate the MuJoCo dataset.
Everything runs on GPU if one is available, otherwise on CPU.

## Commands

All commands are run from `src/`. Every step writes into `outputs/<experiment_name>/`
and the next step reads from there, so `--experiment_name` is the only thing that has
to match.

```bash
cd src
```

**1. Train**

```bash
python train.py --experiment_name name --dataset etth1 --seq_len 24 --epochs 2400
```

Writes `checkpoint.ckpt`, `config.yaml` (the config actually used for training) and
`training_history.json` (loss, per-level loss, lr and wavelet angles per epoch, if learnable is set to True).
Flags: `--experiment_name`, `--dataset`, `--seq_len`, `--epochs`, `--batch_size`,
`--seed`, `--set` (see below).

**2. Sample**

```bash
python sample.py --experiment_name name --num_samples 10000
```

Loads the checkpoint (EMA weights when present), integrates the ODE with the steps
and alpha from the experiment's `config.yaml`, and writes `real_samples.npy` and
`generated_samples.npy`.

**3. Evaluate**

```bash
python evaluation/evaluate.py --experiment_name name
```

Discriminative, predictive, Context-FID and cross-correlation scores, each computed
`--iterations` times (default 5), lower is better.

**4. Visualize**

```bash
python visualization.py --experiment_name name
```

Writes `tsne.png` and `probability_density.png` from the two `.npy` files.
Options: `--n_tsne 1000` (windows per class, `<=0` for all), `--tsne_iter 300`.

**5. Training evolution**

```bash
python plot_metrics.py --experiment_name name
```

Writes `training_evolution.png` (loss, per-level loss, lr, wavelet angles if learnable)
from `training_history.json`. To also get `metrics_evolution.png` (the four metrics
against the epoch), train with inline evaluation:

```bash
python train.py --experiment_name name --dataset etth1 --set training.eval_every=200
```

The seed of `default.yaml` (or `--seed` at training) is saved in the experiment's
`config.yaml` and reused by sampling, evaluation and visualization.

## Overriding the config

`default.yaml` (repository root) is the only config file and documents the model, training,
wavelet and sampling hyperparameters. Any value can be changed from the config file or using command-line arguments:

```bash
python train.py --experiment_name name --dataset etth1 \
  --set wavelet.mode=symmetric loss.strategy=level_mean wavelet.learnable=true
```

## Datasets

`--dataset` is one of `etth1`, `etth2`, `stocks`, `exchange_rate`, `eeg`, `energy`,
`mujoco`. Expected layout:

```
data/
├── ETT-small/ETTh1.csv, ETTh2.csv
├── stocks/stock_data.csv
├── exchange_rate/exchange_rate.txt
├── EEG/EEG_Eye_State.arff
├── energy/energy_data.csv
└── mujoco/mujoco_<seq_len>.npy   (mujoco_24.npy is included)
```

`mujoco_24.npy` is included. Other window lengths are generated locally, one file per length, from the repository root:

```bash
python generate_mujoco.py --n 10000 --window 24 32 64 128 --seed 123
```

## Outputs

```
outputs/<experiment_name>/
├── checkpoint.ckpt            (train.py)
├── config.yaml                (train.py)
├── training_history.json      (train.py)
├── metrics_history.json       (train.py, only if eval_every > 0)
├── real_samples.npy           (sample.py)
├── generated_samples.npy      (sample.py)
├── tsne.png                   (visualization.py)
├── probability_density.png    (visualization.py)
├── training_evolution.png     (plot_metrics.py)
└── metrics_evolution.png      (plot_metrics.py)
```

## Acknowledgements

Utility code (config handling and data loading) and the PyTorch discriminative/predictive score implementations are adapted from [WaveletDiff](https://github.com/GarlicWang/WaveletDiff). The evaluation metrics follow the standard protocol of TimeGAN (Yoon et al., 2019) and Diffusion-TS (Yuan & Qiao, 2024): Context-FID and cross-correlation are adapted from [Diffusion-TS](https://github.com/Y-debug-sys/Diffusion-TS), and `src/evaluation/ts2vec_model/` is taken from [TS2Vec](https://github.com/yuezhihan/ts2vec) (Yue et al., 2022).

Dataset sources: ETTh1/ETTh2 (Zhou et al., 2021), Stocks (Yoon et al., 2019), Exchange rate (Lai et al., 2018), EEG Eye State and Appliances Energy (UCI Machine Learning Repository), MuJoCo hopper (DeepMind Control Suite).
