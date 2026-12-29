"""
The four generation metrics on real_samples.npy / generated_samples.npy of one experiment.
"""

import argparse
import sys
import numpy as np
import torch
import yaml

from discriminative_metrics import discriminative_score_metrics
from predictive_metrics import predictive_score_metrics
from context_fid import Context_FID
from cross_correlation import CrossCorrelLoss
from metric_utils import display_scores


def random_choice(size, num_select=100):
    return np.random.randint(low=0, high=size, size=(num_select,))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment_name', type=str, required=True)
    parser.add_argument('--outputs_dir', type=str, default='../outputs')
    parser.add_argument('--iterations', type=int, default=5)
    args = parser.parse_args()

    base = f"{args.outputs_dir}/{args.experiment_name}"
    real_data      = np.load(f"{base}/real_samples.npy")
    generated_data = np.load(f"{base}/generated_samples.npy")

    with open(f"{base}/config.yaml") as f:
        seed = int(yaml.safe_load(f)['seed'])
    np.random.seed(seed)
    torch.manual_seed(seed)

    print(f"\n{'='*60}")
    print(f"Evaluating: {args.experiment_name}")
    print(f"Seed: {seed}")
    print(f"Real data shape:      {real_data.shape}")
    print(f"Generated data shape: {generated_data.shape}")
    print(f"{'='*60}\n")

    # same number of real and generated windows
    num_samples = min(real_data.shape[0], generated_data.shape[0])
    if real_data.shape[0] > num_samples:
        print(f"WARNING: using {num_samples} samples from real data to match generated.")
    real_data      = real_data     [np.random.choice(len(real_data),      num_samples, replace=False)]
    generated_data = generated_data[np.random.choice(len(generated_data), num_samples, replace=False)]

    data_min = np.min(real_data,      axis=(0, 1), keepdims=True)
    data_max = np.max(real_data,      axis=(0, 1), keepdims=True)
    denom    = np.where((data_max - data_min) == 0, 1.0, (data_max - data_min))
    real_data      = (real_data      - data_min) / denom
    generated_data = (generated_data - data_min) / denom

    iterations = args.iterations

    print("### Discriminative Score ###")
    disc_scores = []
    for i in range(iterations):
        s, _, _ = discriminative_score_metrics(real_data, generated_data)
        disc_scores.append(s)
        print(f"  Iter {i}: {s:.6f}")
    display_scores(disc_scores)
    print()

    print("### Predictive Score ###")
    pred_scores = []
    for i in range(iterations):
        s = predictive_score_metrics(real_data, generated_data)
        pred_scores.append(s)
        print(f"  Iter {i}: {s:.6f}")
    display_scores(pred_scores)
    print()

    print("### Context-FID Score ###")
    fid_scores = []
    for i in range(iterations):
        s = Context_FID(real_data, generated_data)
        fid_scores.append(s)
        print(f"  Iter {i}: {s:.6f}")
    display_scores(fid_scores)
    print()

    print("### Cross-Correlation Score ###")
    x_real = torch.from_numpy(real_data)
    x_fake = torch.from_numpy(generated_data)
    corr_scores = []
    size = min(1000, num_samples)
    for i in range(iterations):
        corr = CrossCorrelLoss(x_real[random_choice(x_real.shape[0], size)], name='CrossCorrelLoss')
        loss = corr.compute(x_fake[random_choice(x_fake.shape[0], size)])
        corr_scores.append(loss.item())
        print(f"  Iter {i}: {loss.item():.6f}")
    display_scores(corr_scores)
    print()

    print(f"\n{'='*60}")
    print(f"SUMMARY: {args.experiment_name}")
    print(f"{'='*60}")
    print(f"Discriminative:    {np.mean(disc_scores):.3f} ± {np.std(disc_scores):.3f}")
    print(f"Predictive:        {np.mean(pred_scores):.3f} ± {np.std(pred_scores):.3f}")
    print(f"Context-FID:       {np.mean(fid_scores):.3f} ± {np.std(fid_scores):.3f}")
    print(f"Cross-Correlation: {np.mean(corr_scores):.3f} ± {np.std(corr_scores):.3f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()