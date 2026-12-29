# Wavelet Flow Matching for Time Series

Code for [Wavelet Flow Matching for Time Series](https://arxiv.org/abs/2609.39374): unconditional generation of
multivariate time series by flow matching on multilevel wavelet coefficients, together with the baselines it is
compared to.

## Repository structure

```
.
├── wavelet_flow_matching/     our method
└── baselines/
    ├── WaveletDiff/
    ├── Diffusion-TS/
    ├── FourierDiffusion/
    ├── FlowTS/
    ├── SigDiffusions/
    ├── GT-GAN/
    ├── KoVAE/
    └── ImagenTime/
```

Each folder is self-contained: it has its own dependencies, its own copy of the data, and its own README.
Run every command from inside the folder of the model, and use one environment per model, since the pinned versions
conflict.

## Quick start

```bash
git clone https://github.com/LucasPoinsignon23/code-baselines.git
cd code-baselines/wavelet_flow_matching

conda create -n fmwavelet python=3.13
conda activate fmwavelet
pip install -r requirements.txt

cd src
python train.py --experiment_name etth1_24 --dataset etth1 --seq_len 24 --epochs 2400
python sample.py --experiment_name etth1_24 --num_samples 10000
python evaluation/evaluate.py --experiment_name etth1_24
```

All options are described in [wavelet_flow_matching/README.md](wavelet_flow_matching/README.md).

## Baselines

| Folder | Paper | Official code | Install from | Entry point |
|---|---|---|---|---|
| `WaveletDiff` | [Wang & Milenkovic, 2025](https://arxiv.org/abs/2510.11839) | [GarlicWang/WaveletDiff](https://github.com/GarlicWang/WaveletDiff) | `requirements.txt` | `run_benchmark.sh` |
| `Diffusion-TS` | [Yuan & Qiao, ICLR 2024](https://openreview.net/forum?id=4h1apFjO99) | [Y-debug-sys/Diffusion-TS](https://github.com/Y-debug-sys/Diffusion-TS) | `requirements.txt` | `main.py` |
| `FourierDiffusion` | [Crabbé et al., 2024](https://arxiv.org/abs/2402.05933) | [JonathanCrabbe/FourierDiffusion](https://github.com/JonathanCrabbe/FourierDiffusion) | `pyproject.toml` | `cmd/train.py`, `cmd/sample.py` |
| `FlowTS` | [Hu et al., 2024](https://arxiv.org/abs/2411.07506) | [UNITES-Lab/FlowTS](https://github.com/UNITES-Lab/FlowTS) | `requirements.txt` | `main.py` |
| `SigDiffusions` | [Barancikova et al., ICLR 2025](https://openreview.net/forum?id=Y8KK9kjgIK) | see the paper | `requirements.txt` | `run_benchmark.py` |
| `GT-GAN` | Jeon et al., NeurIPS 2022 | [Jinsung-Jeon/GT-GAN](https://github.com/Jinsung-Jeon/GT-GAN) (`360c79e`) | `environment.yaml` | `GTGAN.py` |
| `KoVAE` | Naiman et al., ICLR 2024 | [azencot-group/KoVAE](https://github.com/azencot-group/KoVAE) (`bf8cc95`) | `environment.yml` | `run_regular.py` |
| `ImagenTime` | [Naiman et al., NeurIPS 2024](https://arxiv.org/abs/2410.19538) | [azencot-group/ImagenTime](https://github.com/azencot-group/ImagenTime) (`f372626`) | `requirements.yaml` | `run_unconditional.py` |

### Example runs (ETTh1)

```bash
# WaveletDiff: all seven datasets, train + sample + evaluate
cd baselines/WaveletDiff && SEEDS="1 2" LEN=24 bash run_benchmark.sh

# SigDiffusions
cd baselines/SigDiffusions && python run_benchmark.py --dataset etth1 --seq_len 512 --seed 1 --name sig_etth1_T512_s1

# GT-GAN
cd baselines/GT-GAN && python GTGAN.py --data etth1 --seq-len 64 --seed 1 --name gtgan_etth1_T64_s1

# KoVAE
cd baselines/KoVAE && python run_regular.py --dataset etth1 --seq_len 64 --seed 1 --name kovae_etth1_T64_s1

# ImagenTime
cd baselines/ImagenTime && python run_unconditional.py --dataset etth1 --seq_len 64 --seed 1 --name imagentime_etth1_T64_s1

# Diffusion-TS: train, then sample
cd baselines/Diffusion-TS
python main.py --name etth1 --config_file Config/etth.yaml --gpu 0 --train
python main.py --name etth1 --config_file Config/etth.yaml --gpu 0 --sample 0 --milestone 10

# FlowTS: results_folder must be set, --long_len is the window length
cd baselines/FlowTS
export results_folder=./Checkpoints_etth1
python main.py --name etth1 --config_file Config/etth.yaml --gpu 0 --long_len 24 --train
python main.py --name etth1 --config_file Config/etth.yaml --gpu 0 --long_len 24 --sample 0 --milestone 10

# FourierDiffusion: logs to Weights & Biases, offline mode needs no account
cd baselines/FourierDiffusion && pip install -e .
export WANDB_MODE=offline
python cmd/train.py datamodule=etth1 fourier_transform=true
python cmd/sample.py model_id=<run_id>
```

### Changes to the official code

- **WaveletDiff, SigDiffusions, GT-GAN, KoVAE, ImagenTime**: adapted to the seven datasets and to our evaluation. The changes are
  listed in each README and in the docstring of each entry point.
- **FourierDiffusion**: `src/fdiff/dataloaders/shared_datasets.py` adds the benchmark datasets.
- **FlowTS**: the official repository does not include the `engine/` package. It is reconstructed from Diffusion-TS, see
  `engine/README_RECONSTRUCTED.md`.
- **Diffusion-TS, FlowTS, FourierDiffusion**: `visualization.py` is added.

The evaluation logs of ImagenTime for T = 512 and 1024 (three seeds) are in `baselines/ImagenTime/results/`.

## Datasets

ETTh1, ETTh2, Stocks, Exchange rate, EEG Eye State, Appliances Energy and MuJoCo (hopper). The files are included, with
MuJoCo at length 24 only, in the folders that use it. Longer MuJoCo windows are generated with:

```bash
python generate_mujoco.py --n 10000 --window 32 64 128 --seed 123 --data_dir data
```

from `wavelet_flow_matching/`, `baselines/SigDiffusions/`, `baselines/GT-GAN/`, `baselines/KoVAE/` or
`baselines/ImagenTime/`. GT-GAN, KoVAE and ImagenTime also need `24` in the list.

## Evaluation

Four metrics, lower is better: discriminative score, predictive score, Context-FID and cross-correlation, each computed
five times. `evaluation/evaluate.py` reads `real_samples.npy` and `generated_samples.npy` from
`outputs/<experiment_name>/`. The same metric code is used in our folder, WaveletDiff, SigDiffusions, GT-GAN, KoVAE and
ImagenTime.

Diffusion-TS, FlowTS and FourierDiffusion save their samples under other names and formats. To evaluate them, save the
real and generated windows as two arrays of shape `(N, T, channels)` under the names above, then run, from
`wavelet_flow_matching/src/`:

```bash
python evaluation/evaluate.py --outputs_dir <parent_folder> --experiment_name <folder>
```

## Citation

```bibtex
@article{poinsignon2026wavelet,
  title   = {Wavelet Flow Matching for Time Series},
  author  = {Poinsignon, Lucas and da Silva Goncalves, Jorge and Ruiperez-Campillo, Samuel and Vogt, Julia E.},
  journal = {arXiv preprint arXiv:2609.39374},
  year    = {2026}
}
```

Please also cite the baselines you use.

## Licenses

The code in `baselines/` belongs to its original authors and stays under its original license. Diffusion-TS, FlowTS and
FourierDiffusion are MIT-licensed, with the license file in their folder. For the others, see the official repositories.
