# GT-GAN on the benchmark datasets

GT-GAN (Jeon et al., NeurIPS 2022, official code https://github.com/Jinsung-Jeon/GT-GAN, commit 360c79e) adapted to the
seven benchmark datasets and evaluation of the wavelet flow-matching paper, at any window length.

```
python generate_mujoco.py --n 10000 --window 24 32 64 128 512 1024 --seed 123 --data_dir data   # MuJoCo rollouts
python GTGAN.py --data etth1 --seq-len 64 --seed 1 --name gtgan_etth1_T64_s1                    # train + generate
python evaluation/memorization.py outputs/gtgan_etth1_T64_s1 64 etth1
python evaluation/evaluate.py --outputs_dir outputs --experiment_name gtgan_etth1_T64_s1
```

Datasets (`--data`): `etth1`, `etth2`, `stocks`, `eeg`, `exchange_rate`, `mujoco`, `energy`; the raw files are in `data/`
(MuJoCo is generated with `generate_mujoco.py`, generator seed 123, as for the other models).

- `GTGAN.py`: the official networks and training loop (from `GTGAN_energy.py`); its docstring lists every change.
  Hyperparameters per dataset are in `PRESETS` (the authors' README settings for Stocks and Energy, Table 18 of the paper
  for MuJoCo, Energy's for the other datasets); any of them can be overridden on the command line.
- `evaluation/`: the benchmark's metrics (discriminative, predictive, Context-FID, cross-correlation) and the
  memorization ratio, unchanged.
- Model code unchanged from the official repository: `controldiffeq/`, `lib/`, `TorchDiffEqPack/`, `gru_ode_bayes/`,
  `ctfp_tools.py`, `train_misc.py`. Removed: the original scripts, pre-trained weights, the Climate/OU data of
  `gru_ode_bayes`, the TensorFlow metrics and `time_dataset.py`.

Requirements: PyTorch, `torchdiffeq==0.2.2`, `six`, `matplotlib`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `pyyaml`,
`tqdm`, and `mujoco` + `dm_control` for the MuJoCo generation.
