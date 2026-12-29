"""ADDED (not in upstream SigDiffusions).

SigDiffusions on the benchmark datasets (etth1, etth2, stocks, eeg, exchange_rate, mujoco, energy), at any length:

  python run_benchmark.py --dataset etth1 --seq_len 512 --seed 1 --name sig_etth1_T512_s1

runs the upstream pipeline (main.py run-all: log-signatures, training, sampling, Fourier inversion) and writes
outputs/<name>/{real_samples.npy, generated_samples.npy, config.yaml} for evaluation/evaluate.py and
evaluation/memorization.py. The model, training, sampling and inversion code and settings are upstream's
(config/<dataset>.yaml: the authors' Exchange Rates config, made for length-1000 series). Only these change:
- the seed (fixed to 5678 in the configs) and the window length come from the command line;
- MuJoCo is read from data/mujoco/mujoco_<seq_len>.npy (generate_mujoco.py, generator seed 123, as for the
  other models): 24-step rollouts cannot be cut into longer windows;
- --num_samples windows are generated (default 10000, as for the other models; the configs generate 1000);
- each run writes its intermediate files to its own folder outputs/<name>/, so runs can go in parallel;
- JAX allocates GPU memory on demand instead of reserving 75% of it, so several runs can share a GPU.
The real windows written for the evaluation are all stride-1 windows in time order, the same set as for the other
models (upstream trains on a shuffled copy with 1000 windows held out). Both arrays are z-scored with the real
windows' per-channel statistics: the four metrics are unaffected (evaluate.py min-max scales both with the real
data's range), and memorization distances are on the same scale as for the other models.
"""
import argparse
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # before JAX is imported

import numpy as np
import yaml

import shared_datasets
from compute_signatures import compute_signatures
from invert_signatures import invert_signatures
from sample import sample
from train import train

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["etth1", "etth2", "stocks", "eeg", "exchange_rate", "mujoco", "energy"])
    parser.add_argument("--seq_len", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--name", default=None, help="output folder outputs/<name> (default sig_<dataset>_T<seq_len>_s<seed>)")
    parser.add_argument("--num_samples", type=int, default=10000)
    args = parser.parse_args()
    name = args.name or f"sig_{args.dataset}_T{args.seq_len}_s{args.seed}"
    out = os.path.join(HERE, "outputs", name)

    with open(os.path.join(HERE, "config", f"{args.dataset}.yaml")) as f:
        config = yaml.full_load(f)
    d = config["dataset"]
    config["seed"] = args.seed
    d["seq_len"] = args.seq_len
    d["data_path"] = (os.path.join(HERE, "data", "mujoco", f"mujoco_{args.seq_len}.npy") if args.dataset == "mujoco"
                      else os.path.join(HERE, d["data_path"]))
    config["sampling"]["sample_size"] = args.num_samples
    assert args.num_samples % config["sampling"]["sample_batch_size"] == 0, "sample.py draws whole batches"
    config["logging_folders"] = {k: os.path.join(out, k) + "/" for k in config["logging_folders"]}
    for folder in config["logging_folders"].values():
        os.makedirs(folder, exist_ok=True)
    print(f"{name}: {yaml.safe_dump(config)}", flush=True)

    # main.py run-all
    np.random.seed(config["seed"])
    logsigs = compute_signatures(config, name)
    model, data_mean, data_std = train(config, name, logsigs)
    samples = sample(config, name, model, data_mean, data_std, logsigs.shape[1:])
    generated = np.asarray(invert_signatures(config, name, samples), dtype=np.float32)

    # all real windows in time order, z-scored with their per-channel statistics, and the generated windows likewise
    real = getattr(shared_datasets, f"load_{args.dataset}_data")(d["data_path"], args.seq_len, d["dim"])
    m = real.mean((0, 1))
    s = np.array([real[..., c].std() for c in range(real.shape[2])])
    s[s == 0] = 1
    real -= m
    real /= s
    generated = (generated - m) / s
    np.save(os.path.join(out, "real_samples.npy"), real)
    np.save(os.path.join(out, "generated_samples.npy"), generated.astype(np.float32))
    with open(os.path.join(out, "config.yaml"), "w") as f:
        f.write(f"seed: {args.seed}\n")
    print(f"saved {generated.shape} generated and {real.shape} real windows to {out}")


if __name__ == "__main__":
    main()
