# KoVAE on the benchmark datasets

KoVAE (Naiman et al., ICLR 2024, official code https://github.com/azencot-group/KoVAE, commit bf8cc95) adapted to the
seven benchmark datasets and evaluation of the wavelet flow-matching paper, at any window length.

```
python generate_mujoco.py --n 10000 --window 24 32 64 128 512 1024 --seed 123 --data_dir data      # MuJoCo rollouts
python run_regular.py --dataset etth1 --seq_len 64 --seed 1 --name kovae_etth1_T64_s1               # train + generate
python evaluation/memorization.py outputs/kovae_etth1_T64_s1 64 etth1
python evaluation/evaluate.py --outputs_dir outputs --experiment_name kovae_etth1_T64_s1
```

Datasets (`--dataset`): `etth1`, `etth2`, `stocks`, `eeg`, `exchange_rate`, `mujoco`, `energy`; the raw files are in
`data/` (MuJoCo is generated with `generate_mujoco.py`, generator seed 123, as for the other models).

- `run_regular.py`: the official training script on the benchmark data; its docstring lists every change. Loss weights:
  Stocks uses the authors' `stock_regular.sh` (`--w_kl .009 --w_pred_prior .03`), the other datasets the code defaults
  (`.007`, `.005`), since no other setting is released.
- `models/`: the official model, except that the prior creates its tensors on the model's device instead of `.cuda()`.
- `utils/`: official, plus `benchmark_data_loading` in `utils_data.py`; seeding no longer goes through TensorFlow.
- `evaluation/`: the benchmark's metrics and the memorization ratio, unchanged.
- Removed: the original data, metrics (TensorFlow), figures, shell scripts and the irregular-data script.

Requirements: PyTorch, `torchdiffeq` (imported by `controldiffeq`), `numpy`, `pandas`, `scipy`, `scikit-learn`,
`pyyaml`, `tqdm`, and `mujoco` + `dm_control` for the MuJoCo generation.
