"""
Plots the training curves (loss, per-level loss, lr, wavelet angles) and, if the run had eval_every > 0, the evolution of the generation metrics.
"""

import sys
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

SRC_DIR = Path(__file__).parent
sys.path.insert(0, str(SRC_DIR))
from utils import ConfigManager


METRICS = [
    ("discriminative_mean",    "discriminative_std",    "Score",         "Discriminative Score"),
    ("predictive_mean",        "predictive_std",        "MAE",           "Predictive Score"),
    ("cross_correlation_mean", "cross_correlation_std", "Loss",          "Cross-Correlation"),
    ("context_fid_mean",       "context_fid_std",       "FID",           "Context-FID"),
]


def plot_metrics(experiment_dir):
    history_path = experiment_dir / "metrics_history.json"
    if not history_path.exists():
        print(f"[metrics] No metrics_history.json at {history_path} — skipping.")
        return
    history = json.load(open(history_path))
    history.sort(key=lambda r: r["epoch"])
    epochs = [r["epoch"] for r in history]
    print(f"[metrics] {len(history)} evaluation points (epochs {epochs[0]}–{epochs[-1]}).")

    present_keys = set().union(*(set(r.keys()) for r in history))
    present = [(mk, sk, yl, t) for mk, sk, yl, t in METRICS if mk in present_keys]

    header = f"{'Epoch':>7}" + "".join(f"  {t[:22]:>22}" for *_, t in present)
    print(header); print("-" * len(header))
    for r in history:
        row = f"{r['epoch']:>7}"
        for mk, sk, *_ in present:
            row += f"  {r.get(mk, float('nan')):>8.4f} ± {r.get(sk, 0.0):<8.4f}"
        print(row)

    n = len(present); ncols = min(n, 3); nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows), squeeze=False)
    fig.suptitle(f"Metric evolution — {experiment_dir.name}", fontsize=13, fontweight="bold")
    for idx, (mk, sk, ylabel, title) in enumerate(present):
        ax = axes[idx // ncols][idx % ncols]
        means = np.array([r[mk] for r in history])
        stds = np.array([r.get(sk, 0.0) for r in history])
        ax.plot(epochs, means, marker="o", markersize=4, linewidth=1.8, color="steelblue")
        ax.fill_between(epochs, means - stds, means + stds, alpha=0.2, color="steelblue", label="± 1 std")
        best = int(np.argmin(means))
        ax.axvline(epochs[best], color="tomato", linestyle="--", linewidth=1.2,
                   label=f"Best epoch {epochs[best]}\n({means[best]:.4f})")
        ax.scatter([epochs[best]], [means[best]], color="tomato", zorder=5, s=60)
        ax.set_title(title, fontsize=11); ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    for idx in range(len(present), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)
    plt.tight_layout()
    out = experiment_dir / "metrics_evolution.png"
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"[metrics] Figure saved to {out}")


def plot_training(experiment_dir):
    hist_path = experiment_dir / "training_history.json"
    if not hist_path.exists():
        print(f"[training] No training_history.json at {hist_path} — skipping.")
        return
    hist = json.load(open(hist_path))
    hist.sort(key=lambda r: r["epoch"])
    epochs = np.array([r["epoch"] for r in hist])
    loss = np.array([r.get("global_loss", r.get("loss", np.nan)) for r in hist], dtype=float)
    lr = np.array([r["lr"] if r.get("lr") is not None else np.nan for r in hist], dtype=float)
    level_losses = [[d["loss"] if isinstance(d, dict) else d
                     for d in (r.get("level_losses") or [])] for r in hist]
    n_levels = max((len(x) for x in level_losses), default=0)
    print(f"[training] {len(hist)} epochs logged (epochs {epochs[0]}–{epochs[-1]}).")

    # only logged when wavelet.learnable = true
    have_angles = any(r.get("wavelet_angles") is not None for r in hist)
    if have_angles:
        def _angles_of(r):
            wa = r.get("wavelet_angles") or {}
            if "phi_deg" in wa:
                return wa["phi_deg"]
            return [wa.get("phi0_deg", np.nan), wa.get("phi1_deg", np.nan)]
        rows = [_angles_of(r) for r in hist]
        n_angles = max(len(x) for x in rows)
        phi = np.full((len(hist), n_angles), np.nan)
        for i, x in enumerate(rows):
            phi[i, :len(x)] = x
        wa0 = next((r["wavelet_angles"] for r in hist if r.get("wavelet_angles")), {})
        phi_init = np.asarray(wa0.get("phi_init_deg", phi[0]), dtype=float)
        wavelet_label = f"db{n_angles}"
        cfg_path = experiment_dir / "config.yaml"
        if cfg_path.exists():
            try:
                import yaml
                wtype = (yaml.safe_load(open(cfg_path)) or {}).get("wavelet", {}).get("type")
                if wtype not in (None, "auto"):
                    wavelet_label = str(wtype)
            except Exception:
                pass

    ncols = 5 if have_angles else 3
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 4.5))
    fig.suptitle(f"Training evolution — {experiment_dir.name}", fontsize=13, fontweight="bold")

    axes[0].plot(epochs, loss, color="steelblue", linewidth=1.6)
    axes[0].set_yscale("log"); axes[0].set_title("Training loss (total)")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("MSE (log)"); axes[0].grid(True, alpha=0.3)

    # layout is [cA_L, cD_L, ..., cD_1]
    level_names = ["A (approx)"] + [f"d{n_levels - i}" for i in range(1, n_levels)] if n_levels else []
    if n_levels:
        arr = np.full((len(hist), n_levels), np.nan)
        for i, ll in enumerate(level_losses):
            arr[i, :len(ll)] = ll
        for b in range(n_levels):
            axes[1].plot(epochs, arr[:, b], linewidth=1.4,
                         label=level_names[b] if b < len(level_names) else f"L{b}")
        axes[1].set_yscale("log"); axes[1].legend(fontsize=8)
    axes[1].set_title("Per-level loss"); axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("per-level MSE (log)"); axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, lr, color="seagreen", linewidth=1.6)
    axes[2].set_title("Learning rate"); axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("lr"); axes[2].grid(True, alpha=0.3)

    if have_angles:
        colors = plt.cm.tab10(np.arange(n_angles) % 10)

        for j in range(n_angles):
            axes[3].plot(epochs, phi[:, j], color=colors[j], linewidth=1.6,
                         label=rf"$\phi_{{{j}}}$")
            if np.isfinite(phi_init[j]):
                axes[3].axhline(phi_init[j], color=colors[j], ls=":", lw=1, alpha=0.7)
        if np.isfinite(phi_init).all():
            axes[3].text(epochs[0], phi_init[0], f" {wavelet_label}",
                         color=colors[0], fontsize=8, va="bottom")
        axes[3].set_title(rf"Wavelet angles ($\sum_i \phi_i = "
                          rf"{np.nansum(phi_init):.0f}^\circ$ fixed)")
        axes[3].set_xlabel("Epoch"); axes[3].set_ylabel("angle (deg)")
        axes[3].legend(fontsize=8, ncol=2 if n_angles > 4 else 1)
        axes[3].grid(True, alpha=0.3)

        # drift from init, usually << 1 deg so invisible on the absolute axis
        for j in range(n_angles):
            axes[4].plot(epochs, phi[:, j] - phi_init[j], color=colors[j],
                         linewidth=1.6, label=rf"$\phi_{{{j}}}$")
        axes[4].axhline(0.0, color="gray", ls="--", lw=1, alpha=0.7)
        axes[4].set_title(rf"Drift from {wavelet_label} init")
        axes[4].set_xlabel("Epoch")
        axes[4].set_ylabel(r"$\phi_i - \phi_i^{\mathrm{init}}$ (deg)")
        axes[4].legend(fontsize=8, ncol=2 if n_angles > 4 else 1)
        axes[4].grid(True, alpha=0.3)

    plt.tight_layout()
    out = experiment_dir / "training_evolution.png"
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"[training] Figure saved to {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_name", type=str, required=True)
    parser.add_argument("--dataset", type=str, default=None)
    args = parser.parse_args()

    config = ConfigManager().load(dataset_name=args.dataset or "etth1")
    experiment_dir = Path(config["paths"]["output_dir"]) / args.experiment_name
    if not experiment_dir.exists():
        print(f"Experiment dir not found: {experiment_dir}"); sys.exit(1)

    plot_metrics(experiment_dir)
    print()
    plot_training(experiment_dir)


if __name__ == "__main__":
    main()
