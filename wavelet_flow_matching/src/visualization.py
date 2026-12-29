"""
t-SNE and marginal density plots from real_samples.npy / generated_samples.npy, with the same alignment and min-max scaling as evaluate.py.
"""

import matplotlib
matplotlib.use("Agg")
import inspect
from pathlib import Path
import numpy as np
import yaml
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE


def align_and_minmax_scale(real: np.ndarray, generated: np.ndarray, seed: int = None):
    # same as evaluate.py: common sample count, min-max scaling from the real data
    rng = np.random.default_rng(seed)
    num_samples = min(len(real), len(generated))
    real = real[rng.choice(len(real), num_samples, replace=False)]
    generated = generated[rng.choice(len(generated), num_samples, replace=False)]

    data_min = np.min(real, axis=(0, 1), keepdims=True)
    data_max = np.max(real, axis=(0, 1), keepdims=True)
    denom = np.where((data_max - data_min) == 0, 1.0, (data_max - data_min))

    real = (real - data_min) / denom
    generated = (generated - data_min) / denom
    return real, generated, num_samples


def _flatten_for_tsne(x: np.ndarray, agg: str = "mean") -> np.ndarray:
    if agg == "mean":
        return x.mean(axis=2)
    if agg == "flatten":
        return x.reshape(len(x), -1)
    raise ValueError(f"Unknown agg='{agg}' (use 'mean' or 'flatten')")


def _make_tsne(perplexity: float, n_iter: int, seed: int,
               init: str = "pca", learning_rate="auto") -> TSNE:
    kwargs = dict(n_components=2, perplexity=perplexity, init=init,
                  learning_rate=learning_rate, random_state=seed, verbose=0)
    if "max_iter" in inspect.signature(TSNE.__init__).parameters:
        return TSNE(max_iter=n_iter, **kwargs)
    return TSNE(n_iter=n_iter, **kwargs)


def plot_tsne(real: np.ndarray,
              generated: np.ndarray,
              save_path,
              n_tsne: int = 1000,
              perplexity: float = 30.0,
              n_iter: int = 300,
              tsne_init: str = "pca",
              tsne_learning_rate="auto",
              point_size: float = 12.0,
              point_alpha: float = 0.5,
              agg: str = "mean",
              seed: int = 42):
    save_path = Path(save_path)
    rng = np.random.default_rng(seed)

    n = (min(len(real), len(generated)) if n_tsne is None or n_tsne <= 0
         else min(n_tsne, len(real), len(generated)))
    idx = rng.permutation(min(len(real), len(generated)))[:n]
    joint = np.concatenate([_flatten_for_tsne(real[idx], agg=agg),
                            _flatten_for_tsne(generated[idx], agg=agg)], axis=0)
    perp = float(min(perplexity, max(5.0, (2 * n - 1) / 3.0 - 1)))
    emb = _make_tsne(perp, n_iter, seed,
                     init=tsne_init, learning_rate=tsne_learning_rate).fit_transform(joint)

    fig, ax = plt.subplots(1, 1, figsize=(6.5, 5.5))
    scatter_kw = {"edgecolors": "none"}
    if point_size is not None:
        scatter_kw["s"] = point_size
    ax.scatter(emb[:n, 0], emb[:n, 1], c="red", alpha=point_alpha, label="Real", **scatter_kw)
    ax.scatter(emb[n:, 0], emb[n:, 1], c="blue", alpha=point_alpha, label="Generated", **scatter_kw)
    leg = ax.legend(loc="upper right", framealpha=0.9)
    for h in getattr(leg, "legend_handles", getattr(leg, "legendHandles", [])):
        h.set_alpha(1.0)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] t-SNE saved to {save_path} "
          f"({n} windows/class, perplexity={perp:.1f})")


def plot_density(real: np.ndarray,
                 generated: np.ndarray,
                 save_path,
                 max_kde_points: int = 200_000,
                 seed: int = 42):
    save_path = Path(save_path)
    rng = np.random.default_rng(seed)

    def _pool(x):
        v = x.ravel()
        if v.size > max_kde_points:
            v = v[rng.choice(v.size, max_kde_points, replace=False)]
        return v

    fig, ax = plt.subplots(1, 1, figsize=(6.5, 4.5))
    sns.kdeplot(x=_pool(real), fill=True, color="red", alpha=0.35,
                linewidth=1.5, label="Real", ax=ax)
    sns.kdeplot(x=_pool(generated), fill=True, color="blue", alpha=0.35,
                linewidth=1.5, label="Generated", ax=ax)
    ax.set_xlabel("Data Value")
    ax.set_ylabel("Probability Density")
    ax.legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] probability density saved to {save_path}")


def plot_from_arrays(experiment_dir, n_tsne: int = 1000, tsne_iter: int = 300,
                     seed: int = 42):
    experiment_dir = Path(experiment_dir)
    real_data = np.load(experiment_dir / "real_samples.npy")
    generated_data = np.load(experiment_dir / "generated_samples.npy")
    real_s, gen_s, _ = align_and_minmax_scale(real_data, generated_data, seed=seed)
    plot_tsne(real_s, gen_s, experiment_dir / "tsne.png", n_tsne=n_tsne,
              n_iter=tsne_iter, seed=seed)
    plot_density(real_s, gen_s, experiment_dir / "probability_density.png", seed=seed)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Regenerate the t-SNE / density figures from saved arrays")
    parser.add_argument("--experiment_name", type=str, required=True)
    parser.add_argument("--outputs_dir", type=str, default="../outputs")
    parser.add_argument("--n_tsne", type=int, default=1000,
                        help="Windows per class in the t-SNE; <=0 uses all")
    parser.add_argument("--tsne_iter", type=int, default=300,
                        help="t-SNE iterations; 1000 gives a converged embedding")
    parser.add_argument("--seed", type=int, default=None,
                        help="defaults to the seed of the experiment's config.yaml")
    a = parser.parse_args()

    experiment_dir = Path(a.outputs_dir) / a.experiment_name
    seed = a.seed
    if seed is None:
        with open(experiment_dir / "config.yaml") as f:
            seed = int(yaml.safe_load(f)["seed"])
    print(f"[viz] seed={seed}")

    plot_from_arrays(experiment_dir, n_tsne=a.n_tsne, tsne_iter=a.tsne_iter, seed=seed)
