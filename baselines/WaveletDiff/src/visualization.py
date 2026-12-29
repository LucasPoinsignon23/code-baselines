"""
Post-hoc visualisation for WaveletDiff — IDENTICAL figures to the Flow-Matching repo.

Produces, from arrays already written by sample.py:
  1. tsne.png                 -- t-SNE embedding, real vs generated.
  2. probability_density.png  -- KDE of the marginal value distribution.
  3. samples_grid.png         -- 5 random REAL windows vs 5 random GENERATED windows.

    cd src
    python train.py  --experiment_name stocks --dataset stocks
    python sample.py --experiment_name stocks --dataset stocks
    python visualization.py --experiment_name stocks

This file is a pure ADDITION: it imports nothing from this repo and modifies nothing.
It reads outputs/<exp>/real_samples.npy plus the generated array, whose name depends
on the sampler (ddpm_samples.npy / ddim_samples.npy) and is auto-detected.

Preprocessing matches evaluation.ipynb cells 3-4 exactly, so the figures live in the
same space as the reported metrics:
    (i)  align:  n = min(N_real, N_gen), sample without replacement from both;
    (ii) min-max scale BOTH arrays with statistics from the REAL data only,
             x_scaled = (x - min_real) / (max_real - min_real),
         with a guard denom = 1 for zero-range features.
This is why the density plot is supported on [0, 1].
"""

import matplotlib
matplotlib.use("Agg")          # headless-safe (HPC / SLURM nodes without a display)

import inspect
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE

# torch is imported lazily inside generate_samples_from_model so that the plotting
# helpers below can be reused on plain .npy files without a torch runtime.


# ----------------------------------------------------------------------------------
# Preprocessing — exact evaluate.py protocol
# ----------------------------------------------------------------------------------

def align_and_minmax_scale(real: np.ndarray, generated: np.ndarray, seed: int = None):
    """Align sample counts and min-max scale both arrays using REAL statistics.

    Args:
        real:      (N_real, T, D)
        generated: (N_gen,  T, D)
    Returns:
        real_scaled, generated_scaled, num_samples
    """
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
    """Map (N, T, D) windows to (N, p) vectors fed to t-SNE.

    agg="mean"    -> average over the feature axis, p = T   (TimeGAN / Diffusion-TS convention)
    agg="flatten" -> concatenate all channels,     p = T * D
    """
    if agg == "mean":
        return x.mean(axis=2)
    if agg == "flatten":
        return x.reshape(len(x), -1)
    raise ValueError(f"Unknown agg='{agg}' (use 'mean' or 'flatten')")


def _make_tsne(perplexity: float, n_iter: int, seed: int,
               init: str = "pca", learning_rate="auto") -> TSNE:
    """TSNE compatible with sklearn <1.5 (n_iter) and >=1.5 (max_iter).

    Defaults reproduce WaveletDiff's src/evaluation/metric_utils.py::visualization,
    which calls TSNE(n_components=2, verbose=1, perplexity=30, max_iter=300) and
    therefore inherits the sklearn defaults init='pca', learning_rate='auto'.
    """
    kwargs = dict(n_components=2, perplexity=perplexity, init=init,
                  learning_rate=learning_rate, random_state=seed, verbose=0)
    if "max_iter" in inspect.signature(TSNE.__init__).parameters:
        return TSNE(max_iter=n_iter, **kwargs)
    return TSNE(n_iter=n_iter, **kwargs)


def destandardize(x: np.ndarray, norm_stats) -> np.ndarray:
    """Undo the loaders' feature-wise standardisation, returning ORIGINAL data units.

    create_sliding_windows applies z = (x - mean) / std with per-feature statistics
    computed over the whole series before windowing, so the inverse is simply
        x = z * std + mean
    broadcast over (N, T, D). norm_stats=None (normalize_data: false) -> identity.
    """
    if norm_stats is None:
        return x
    mean = np.asarray(norm_stats["mean"], dtype=np.float64).reshape(1, 1, -1)
    std = np.asarray(norm_stats["std"], dtype=np.float64).reshape(1, 1, -1)
    return x * std + mean


def _raw_series(name: str, data_dir: str):
    """Raw (timesteps, n_features) array for `name`, before any normalisation."""
    import pandas as pd
    name = name.lower()
    if name.startswith("ett"):
        return pd.read_csv(f"{data_dir}/ETT-small/ETT{name[-2:]}.csv").values[:, 1:].astype(np.float32)
    if name == "fmri":
        from scipy.io import loadmat
        return loadmat(f"{data_dir}/fMRI/sim4.mat")["ts"].astype(np.float32)
    if name == "exchange_rate":
        return pd.read_csv(f"{data_dir}/exchange_rate/exchange_rate.txt", header=None).values.astype(np.float32)
    if name == "stocks":
        return pd.read_csv(f"{data_dir}/stocks/stock_data.csv").values.astype(np.float32)
    if name == "energy":
        return pd.read_csv(f"{data_dir}/energy/energy_data.csv").values.astype(np.float32)
    if name == "eeg":
        from scipy.io import arff
        rec, _ = arff.loadarff(f"{data_dir}/EEG/EEG_Eye_State.arff")
        return pd.DataFrame(rec).values[:, :-1].astype(np.float32)
    if name == "mujoco":
        return None                      # handled separately: 3-D trajectories
    raise ValueError(f"Unsupported dataset: {name}")


def _norm_stats_for(name: str, data_dir: str, seq_len: int):
    """Per-feature (mean, std) exactly as create_sliding_windows computes them.

    For the 2-D datasets the statistics are taken over the RAW series before
    windowing. MuJoCo is the exception: load_mujoco_data re-windows (n_traj,
    traj_len, n_feat) trajectories first and then computes mean/std over the
    FLATTENED windows, which weights interior timesteps more heavily because the
    windows overlap. That asymmetry is reproduced here so the numbers match.
    """
    name = name.lower()
    if name == "mujoco":
        arr = np.load(f"{data_dir}/mujoco/mujoco.npy").astype(np.float32)
        if arr.ndim == 3:
            n_traj, traj_len, n_feat = arr.shape
            windows = (arr if traj_len == seq_len else np.concatenate(
                [arr[:, i:i + seq_len, :] for i in range(traj_len - seq_len + 1)], axis=0))
            flat = windows.reshape(-1, n_feat)
        else:
            flat = arr
        mean, std = flat.mean(0), flat.std(0)
    else:
        X = _raw_series(name, data_dir)
        mean, std = np.mean(X, axis=0), np.std(X, axis=0)
    return {"mean": mean, "std": np.where(std == 0, 1.0, std)}


def _load_norm_stats(experiment_dir, dataset: str = None,
                     data_dir: str = '../data', seq_len: int = 24):
    """Per-feature z-score statistics for the run, or None.

      1. outputs/<exp>/norm_stats.npz, if train.py or a previous call cached it;
      2. an explicit --dataset, if given;
      3. outputs/<exp>/config.yaml, which the patched train.py writes.
    They are a deterministic function of the raw file, so nothing has to be stored
    at training time and train.py / sample.py stay untouched.
    """
    experiment_dir = Path(experiment_dir)
    cached = experiment_dir / "norm_stats.npz"
    if cached.exists():
        z = np.load(cached)
        return {"mean": z["mean"], "std": z["std"]}

    if dataset is not None:
        try:
            ns = _norm_stats_for(dataset, data_dir, seq_len)
            np.savez(cached, **ns)
            print(f"[viz] norm_stats computed for '{dataset}' (--dataset), cached at {cached}")
            return ns
        except Exception as exc:
            print(f"[viz] --dataset {dataset} failed ({type(exc).__name__}: {exc}).")
            return None

    cfg_path = experiment_dir / "config.yaml"
    if not cfg_path.exists():
        print(f"[viz] no config.yaml in {experiment_dir} (upstream train.py does not "
              f"write one) and no --dataset given; grid stays standardised.")
        return None
    try:
        import yaml
        with open(cfg_path) as fh:
            cfg = yaml.safe_load(fh)
        if not cfg["data"].get("normalize_data", True):
            print("[viz] run used normalize_data: false; grid already in original units.")
            return None
        ns = _norm_stats_for(cfg["dataset"]["name"], cfg["data"]["data_dir"],
                             cfg["dataset"]["seq_len"])
        np.savez(cached, **ns)
        print(f"[viz] norm_stats recomputed for '{cfg['dataset']['name']}', cached at {cached}")
        return ns
    except Exception as exc:
        print(f"[viz] could not recompute norm_stats ({type(exc).__name__}: {exc}); "
              f"grid stays standardised. Run this from src/ so '../data' resolves.")
        return None


# ----------------------------------------------------------------------------------
# Figure 1 — t-SNE + probability density
# ----------------------------------------------------------------------------------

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
    """Joint t-SNE embedding of real and generated windows, saved as its own figure.

    Follows WaveletDiff's metric_utils.visualization():
      * anal_sample_no = min(1000, len(real));
      * ONE permutation index applied to BOTH arrays;
      * each window reduced to its feature-mean, x_bar[i, t] = (1/D) sum_d x[i, t, d];
      * real and generated stacked and embedded by a SINGLE t-SNE fit (t-SNE has no
        out-of-sample extension, so two separate fits would not be comparable);
      * TSNE(perplexity=30, init='pca', learning_rate='auto').

    ITERATIONS: WaveletDiff's metric_utils.visualization hardcodes max_iter=300, but
    the figures in the paper span roughly +/-100, which 300 iterations cannot produce
    -- at 300 the optimiser is still inside the early-exaggeration phase and the
    embedding stays near its initialisation scale (+/-13 measured on ETTh1). The same
    data at max_iter=1000 spans +/-75, at 3000 +/-98. The default here stays at 300,
    matching the shipped code; pass n_iter=1000 to converge and reproduce the
    published scale.

    SAMPLE COUNT: the extent is essentially independent of n (12.7 -> 13.4 going from
    1000 to 10000 per class), so n controls only how dense the cloud looks. n_tsne<=0
    embeds every aligned window.

    WaveletDiff leaves alpha=0.2 and the DEFAULT marker size (s ~ 36); at 2000 points
    those big translucent discs overlap into a blur, so the defaults here are s=12,
    alpha=0.5 — same embedding, individually resolvable points. Pass point_size=None,
    point_alpha=0.2 for their exact rendering.
    """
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
                 agg: str = "pooled",
                 x_range="auto",
                 x_quantile: float = 0.999,
                 max_kde_points: int = 200_000,
                 seed: int = 42):
    """KDE of the marginal value distribution, saved as its own figure.

    agg="pooled" (default) uses every scalar value (all windows, all time steps, all
    channels): the empirical marginal of the min-max-scaled data, supported on [0, 1]
    for the real series by construction.

    agg="mean" first averages over the feature axis, x_bar[i, t] = (1/D) sum_d
    x[i, t, d], which is what Diffusion-TS / FlowTS plot. BE AWARE THESE ARE NOT
    INTERCHANGEABLE. Averaging over D channels cancels per-channel errors, so it is a
    much weaker test: on ETTh1, a generator that over-smooths the marginal scores a
    Wasserstein distance of 0.146 pooled versus 0.0033 channel-mean -- a factor of 44.
    Use "mean" to compare against published figures, "pooled" to actually stress the
    model. Neither is measured by the discriminative / predictive / context-FID /
    correlational scores, so a good metric table and an over-smoothed pooled density
    are perfectly consistent.

    x_range="auto" clips the x-axis to the central x_quantile of the pooled values,
    always widening to include ALL of the real support. Real is exactly [0, 1] after
    align_and_minmax_scale, so any wider axis is driven purely by generated outliers:
    a handful of values at -6 and 8 stretch the axis to [-6, 8] while contributing no
    visible mass, squeezing the informative region into a spike. The fraction of
    generated values left off-axis is reported, so nothing is hidden silently. Pass
    x_range=(lo, hi) to set it manually, or x_range=None for matplotlib's autoscale
    (the previous behaviour).

    Values are subsampled to max_kde_points because gaussian_kde costs O(n x grid) and
    2e5 draws already exceed what the bandwidth can resolve.
    """
    if agg not in ("pooled", "mean"):
        raise ValueError(f"Unknown agg='{agg}' (use 'pooled' or 'mean')")
    save_path = Path(save_path)
    rng = np.random.default_rng(seed)

    def _pool(x):
        v = (x.mean(axis=2) if agg == "mean" else x).ravel()
        if v.size > max_kde_points:
            v = v[rng.choice(v.size, max_kde_points, replace=False)]
        return v

    fig, ax = plt.subplots(1, 1, figsize=(6.5, 4.5))
    real_v, gen_v = _pool(real), _pool(generated)
    sns.kdeplot(x=real_v, fill=True, color="red", alpha=0.35,
                linewidth=1.5, label="Real", ax=ax)
    sns.kdeplot(x=gen_v, fill=True, color="blue", alpha=0.35,
                linewidth=1.5, label="Generated", ax=ax)
    ax.set_xlabel("Data Value")
    ax.set_ylabel("Probability Density")
    ax.legend(loc="upper right", framealpha=0.9)

    hidden = 0.0
    if x_range == "auto":
        q = (1.0 - x_quantile) / 2.0
        lo, hi = np.quantile(np.concatenate([real_v, gen_v]), [q, 1.0 - q])
        lo, hi = min(lo, real_v.min()), max(hi, real_v.max())   # never clip real
        pad = 0.05 * (hi - lo) if hi > lo else 0.05
        lo, hi = lo - pad, hi + pad
        ax.set_xlim(lo, hi)
        hidden = float(np.mean((gen_v < lo) | (gen_v > hi)))
    elif x_range is not None:
        ax.set_xlim(*x_range)
        hidden = float(np.mean((gen_v < x_range[0]) | (gen_v > x_range[1])))

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    note = (f", {100*hidden:.3f}% of generated values outside the x-range"
            if hidden > 0 else "")
    print(f"[viz] probability density saved to {save_path} (agg='{agg}'{note})")


# ----------------------------------------------------------------------------------
# Figure 2 — 5 real windows vs 5 generated windows
# ----------------------------------------------------------------------------------

def plot_series_grid(real: np.ndarray,
                     generated: np.ndarray,
                     save_path,
                     n_series: int = 5,
                     channels=None,
                     center: str = "none",
                     share_y: str = "row",
                     margin: float = 0.10,
                     linewidth: float = 1.0,
                     serif: bool = True,
                     twin_scale: str = "off",
                     twin_threshold: float = 50.0,
                     legend: str = "figure",
                     seed: int = 42):
    """n_series random REAL windows on the left, GENERATED ones on the right.

    Args:
        channels:  subset of channel indices (None = all, the default).
        center:    per-window, per-channel level removal applied BEFORE plotting.
                   'none' (default) -> absolute values, exactly as the series are.
                   'first' -> x_t - x_0 ; 'mean' -> x_t - mean_t(x). Centring is the
                   only way to compare AMPLITUDE across panels when windows sit at
                   very different levels (for stocks the window level spans 53 to
                   1228 while the within-window range is ~10% of the level), but it
                   is a transformation of the data, so it is off by default.
        share_y:   'row' (default) -> both panels of a row share limits, so real and
                   generated are on one scale; 'all'; 'none' -> per-panel autoscale.
        twin_scale: 'off' (default) -> every channel on one axis, at its true scale,
                   whichever channel dominates. 'auto' -> channels whose typical
                   magnitude differs by more than twin_threshold move to a right-hand
                   twin axis (dashed, labelled "(right)"); useful for OHLCV, where
                   Volume is ~1.6e4x the price channels.
                legend:    'figure' (one legend for the whole grid, default), 'panel', 'none'.
    """
    save_path = Path(save_path)
    rng = np.random.default_rng(seed)

    idx_r = rng.choice(len(real), n_series, replace=False)
    idx_g = rng.choice(len(generated), n_series, replace=False)

    # ---- remove the per-window level (vectorised over the whole array) ----------
    if center == "first":
        real = real - real[:, :1, :]
        generated = generated - generated[:, :1, :]
    elif center == "mean":
        real = real - real.mean(axis=1, keepdims=True)
        generated = generated - generated.mean(axis=1, keepdims=True)
    elif center != "none":
        raise ValueError(f"Unknown center='{center}' (use 'first', 'mean' or 'none')")

    n_feat = real.shape[2]
    chans = list(range(n_feat)) if channels is None else list(channels)
    t = np.arange(real.shape[1])

    sel = np.concatenate([real[idx_r], generated[idx_g]], axis=0)

    # ---- split channels by order of magnitude ----------------------------------
    primary, secondary = list(chans), []
    if twin_scale == "auto" and len(chans) > 1:
        mag = np.array([np.median(np.abs(sel[:, :, d])) for d in chans])
        mag = np.where(mag == 0, np.finfo(float).eps, mag)
        if mag.max() / mag.min() > twin_threshold:
            cut = np.sqrt(mag.max() * mag.min())
            primary = [d for d, m in zip(chans, mag) if m <= cut]
            secondary = [d for d, m in zip(chans, mag) if m > cut]

    if len(chans) <= 10:
        cmap = [plt.get_cmap("tab10")(k % 10) for k in range(len(chans))]
    else:
        cmap = list(plt.get_cmap("viridis")(np.linspace(0, 0.95, len(chans))))
    color = {d: cmap[k] for k, d in enumerate(chans)}

    col_specs = [("Real samples", real, idx_r), ("Generated samples", generated, idx_g)]

    def _limits(windows, group):
        if not group:
            return None
        lo = min(float(w[:, group].min()) for w in windows)
        hi = max(float(w[:, group].max()) for w in windows)
        pad = margin * (hi - lo) if hi > lo else (abs(hi) * 0.05 + 1e-9)
        return lo - pad, hi + pad

    all_windows = [real[i] for i in idx_r] + [generated[i] for i in idx_g]
    if share_y == "all":
        glob_p, glob_s = _limits(all_windows, primary), _limits(all_windows, secondary)

    rc = {"font.family": "serif", "mathtext.fontset": "dejavuserif"} if serif else {}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(n_series, 2, figsize=(10, 1.9 * n_series), squeeze=False)
        fig_handles, fig_labels = [], []

        for row in range(n_series):
            row_windows = [data[idx[row]] for _, data, idx in col_specs]
            if share_y == "row":
                lim_p, lim_s = _limits(row_windows, primary), _limits(row_windows, secondary)
            elif share_y == "all":
                lim_p, lim_s = glob_p, glob_s
            else:
                lim_p = lim_s = None

            for col, (title, _, _) in enumerate(col_specs):
                ax = axes[row][col]
                window = row_windows[col]
                handles, labels = [], []

                for d in primary:
                    ln, = ax.plot(t, window[:, d], color=color[d], linewidth=linewidth)
                    handles.append(ln); labels.append(f"Feature {d}")
                if lim_p is not None:
                    ax.set_ylim(*lim_p)
                ax.tick_params(labelsize=7)
                if center != "none":
                    ax.axhline(0.0, color="0.6", linewidth=0.6, zorder=0)

                if secondary:
                    ax2 = ax.twinx()
                    for d in secondary:
                        ln, = ax2.plot(t, window[:, d], color=color[d],
                                       linewidth=linewidth, linestyle="--")
                        handles.append(ln); labels.append(f"Feature {d} (right)")
                    if lim_s is not None:
                        ax2.set_ylim(*lim_s)
                    ax2.tick_params(labelsize=7)
                    ax2.yaxis.get_offset_text().set_fontsize(6)

                if not fig_handles:
                    fig_handles, fig_labels = handles, labels
                if legend == "panel":
                    ax.legend(handles, labels, fontsize=6, loc="best", framealpha=0.65,
                              facecolor="white", edgecolor="none", handlelength=1.4,
                              borderpad=0.25, labelspacing=0.25)
                if row == 0:
                    ax.set_title(title, fontsize=11)

        # A single legend above the grid keeps every panel free of overlay.
        if legend == "figure" and fig_handles:
            fig.legend(fig_handles, fig_labels, fontsize=8, loc="upper center",
                       bbox_to_anchor=(0.5, 1.02), ncol=min(len(fig_labels), 6),
                       frameon=False, handlelength=1.6)
            plt.tight_layout(rect=(0, 0, 1, 0.975))
        else:
            plt.tight_layout()

        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    note = f", twin axis for {secondary}" if secondary else ""
    print(f"[viz] {n_series} real vs {n_series} generated series saved to {save_path} "
          f"(channels={chans}, center='{center}', share_y='{share_y}'{note})")


# ----------------------------------------------------------------------------------
# Driver — read the arrays sample.py wrote, then plot everything
# ----------------------------------------------------------------------------------

def plot_from_arrays(experiment_dir, n_tsne: int = 1000, tsne_iter: int = 300,
                     n_series: int = 5,
                     channels=None, center: str = "none", density_agg: str = "pooled",
                     x_quantile: float = 0.999,
                     share_y: str = "row",
                     twin_scale: str = "off", unstandardize: bool = True,
                     dataset: str = None, data_dir: str = "../data", seed: int = 42):
    """Rebuild both figures from real_samples.npy / generated_samples.npy (no model needed)."""
    experiment_dir = Path(experiment_dir)
    real_data = np.load(experiment_dir / "real_samples.npy")

    # sample.py names the generated file after the sampler: ddpm_samples.npy or
    # ddim_samples.npy (generated_samples.npy is the Flow-Matching repo's name).
    found = [experiment_dir / c for c in
             ("ddpm_samples.npy", "ddim_samples.npy", "generated_samples.npy")
             if (experiment_dir / c).exists()]
    # Pick the most recent, not the first by name: a leftover ddpm_samples.npy from
    # an earlier run would otherwise silently shadow a fresh ddim_samples.npy.
    gen_path = max(found, key=lambda q: q.stat().st_mtime) if found else None
    if len(found) > 1:
        print(f"[viz] {len(found)} generated arrays present "
              f"({', '.join(q.name for q in found)}); using the most recent.")
    if gen_path is None:
        raise FileNotFoundError(
            f"No generated samples in {experiment_dir}. Expected one of "
            f"ddpm_samples.npy / ddim_samples.npy / generated_samples.npy — "
            f"run sample.py --experiment_name {experiment_dir.name} first.")
    print(f"[viz] using {gen_path.name}")
    generated_data = np.load(gen_path)
    real_s, gen_s, _ = align_and_minmax_scale(real_data, generated_data, seed=seed)
    plot_tsne(real_s, gen_s, experiment_dir / "tsne.png", n_tsne=n_tsne,
              n_iter=tsne_iter, seed=seed)
    plot_density(real_s, gen_s, experiment_dir / "probability_density.png",
                 agg=density_agg, x_quantile=x_quantile, seed=seed)

    ns = _load_norm_stats(experiment_dir, dataset=dataset,
                          data_dir=data_dir) if unstandardize else None
    plot_series_grid(destandardize(real_data, ns), destandardize(generated_data, ns),
                     experiment_dir / "samples_grid.png",
                     n_series=n_series, channels=channels, center=center,
                     share_y=share_y, twin_scale=twin_scale, seed=seed)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Regenerate the t-SNE / density / sample-grid figures from saved arrays")
    parser.add_argument("--experiment_name", type=str, required=True)
    parser.add_argument("--outputs_dir", type=str, default="../outputs")
    parser.add_argument("--n_tsne", type=int, default=1000,
                        help="Windows per class in the t-SNE; <=0 uses all")
    parser.add_argument("--tsne_iter", type=int, default=300,
                        help="t-SNE iterations; 300 = WaveletDiff shipped code, "
                             "1000 = converged (paper-scale embedding)")
    parser.add_argument("--n_plot_series", type=int, default=5)
    parser.add_argument("--channels", type=int, nargs="+", default=None,
                        help="Channel indices to draw in the grid (default: all)")
    parser.add_argument("--center", type=str, default="none",
                        choices=["first", "mean", "none"],
                        help="Per-window level removal before plotting the grid "
                             "(default: none, absolute values)")
    parser.add_argument("--share_y", type=str, default="row",
                        choices=["row", "all", "none"])
    parser.add_argument("--twin_scale", type=str, default="off", choices=["off", "auto"],
                        help="'auto' puts large-magnitude channels on a right-hand axis")
    parser.add_argument("--standardized", action="store_true",
                        help="Draw the grid in the standardised space instead of original units")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Dataset name, for de-standardising the grid when "
                             "outputs/<exp>/config.yaml is absent")
    parser.add_argument("--data_dir", type=str, default="../data")
    parser.add_argument("--density_agg", type=str, default="pooled",
                        choices=["pooled", "mean"],
                        help="pooled = every value (strict); mean = channel-mean "
                             "first, as Diffusion-TS/FlowTS plot (much weaker)")
    parser.add_argument("--x_quantile", type=float, default=0.999,
                        help="Central quantile of pooled values kept on the density "
                             "x-axis; 1.0 disables clipping. Real support is always shown")
    parser.add_argument("--seed", type=int, default=42)
    a = parser.parse_args()

    plot_from_arrays(Path(a.outputs_dir) / a.experiment_name,
                     n_tsne=a.n_tsne, tsne_iter=a.tsne_iter, n_series=a.n_plot_series,
                     channels=a.channels, center=a.center, density_agg=a.density_agg, x_quantile=a.x_quantile,
                     share_y=a.share_y,
                     twin_scale=a.twin_scale, unstandardize=not a.standardized,
                     dataset=a.dataset, data_dir=a.data_dir, seed=a.seed)
