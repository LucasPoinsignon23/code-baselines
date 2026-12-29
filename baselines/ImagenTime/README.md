# ImagenTime on the benchmark datasets

ImagenTime (Naiman et al., NeurIPS 2024, official code https://github.com/azencot-group/ImagenTime, commit f372626)
adapted to the seven benchmark datasets and evaluation of the wavelet flow-matching paper, at any window length.

```
python generate_mujoco.py --n 10000 --window 24 32 64 128 512 1024 --seed 123 --data_dir data      # MuJoCo rollouts
python run_unconditional.py --dataset etth1 --seq_len 64 --seed 1 --name imagentime_etth1_T64_s1   # train + generate
python evaluation/memorization.py outputs/imagentime_etth1_T64_s1 64 etth1
python evaluation/evaluate.py --outputs_dir outputs --experiment_name imagentime_etth1_T64_s1
```

Datasets (`--dataset`): `etth1`, `etth2`, `stocks`, `eeg`, `exchange_rate`, `mujoco`, `energy`; the raw files are in
`data/` (MuJoCo is generated with `generate_mujoco.py`, generator seed 123, as for the other models).

- `run_unconditional.py`: the official training loop on the benchmark data. Its docstring gives the rule that sets the
  image transform from T (delay embedding up to T = 256, STFT above), which reproduces every official config of the
  repository at its own length, and lists every change. All values can be overridden on the command line.
- `models/`: the official model, except that `img_to_ts` returns its result on the model's device instead of `.cuda()`.
- `utils/`: official, plus `benchmark_data_loading` in `utils_data.py`; the loaders of the authors' own data archive are
  imported only when used.
- `evaluation/`: the benchmark's metrics and the memorization ratio, unchanged.
- Removed: the conditional and visualization scripts and configs, the official metrics and the S4 models they use.

Requirements: PyTorch, `torchaudio` (same version as PyTorch), `numpy`, `pandas`, `scipy`, `scikit-learn`, `pyyaml`,
`tqdm`, and `mujoco` + `dm_control` for the MuJoCo generation.
