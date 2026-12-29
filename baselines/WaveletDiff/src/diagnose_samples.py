"""
Diagnose a broken experiment directory.

    cd src
    python diagnose_samples.py --experiment_name etth1

Distinguishes the three things that produce a density plot where the real data is a
spike and the generated data spans a much wider range:

  (A) sampler divergence   -- generated values orders of magnitude beyond the real
                              range, possibly with NaN/Inf. A model problem.
  (B) stale / mismatched   -- real_samples.npy and the generated array come from
      files                   different runs (different shapes, or timestamps that
                              straddle the checkpoint). A bookkeeping problem.
  (C) neither              -- arrays agree in shape and scale; the figure is telling
                              you something real about the model's marginal.
"""

import argparse
from pathlib import Path
from datetime import datetime

import numpy as np


CANDIDATES = ("ddpm_samples.npy", "ddim_samples.npy", "generated_samples.npy")


def _stamp(p: Path) -> str:
    return datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")


def describe(name: str, a: np.ndarray) -> None:
    finite = np.isfinite(a)
    print(f"  {name:<22} shape={str(a.shape):<18} dtype={a.dtype}")
    print(f"  {'':<22} min={np.nanmin(a):>12.4g}  max={np.nanmax(a):>12.4g}  "
          f"mean={np.nanmean(a):>10.4g}  std={np.nanstd(a):>10.4g}")
    if not finite.all():
        print(f"  {'':<22} !! non-finite: {(~finite).sum()} of {a.size} "
              f"({100 * (~finite).mean():.3f}%)  NaN={np.isnan(a).sum()}  "
              f"Inf={np.isinf(a).sum()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment_name", type=str, required=True)
    ap.add_argument("--outputs_dir", type=str, default="../outputs")
    args = ap.parse_args()

    d = Path(args.outputs_dir) / args.experiment_name
    if not d.exists():
        raise SystemExit(f"No such directory: {d}")

    print(f"\n=== {d} ===\n")

    # ---- file inventory & timestamps -------------------------------------------
    ckpt = d / "checkpoint.ckpt"
    print("Files:")
    for p in sorted(d.iterdir()):
        if p.is_file():
            print(f"  {_stamp(p)}  {p.stat().st_size / 1e6:>9.2f} MB  {p.name}")

    present = [c for c in CANDIDATES if (d / c).exists()]
    if not present:
        raise SystemExit("\nNo generated array found; run train.py or sample.py first.")
    if len(present) > 1:
        print(f"\n!! {len(present)} generated arrays present: {present}")
        print("   visualization.py picks the most recent. If an old one is stale, delete it.")

    real_p = d / "real_samples.npy"
    gen_p = max((d / c for c in present), key=lambda p: p.stat().st_mtime)
    print(f"\nUsing generated array: {gen_p.name}")

    # ---- (B) staleness ---------------------------------------------------------
    print("\n--- (B) file consistency ---")
    if ckpt.exists():
        if gen_p.stat().st_mtime < ckpt.stat().st_mtime:
            print("  !! generated array is OLDER than checkpoint.ckpt -> stale, re-sample")
        else:
            print("  generated array is newer than the checkpoint (ok)")
    dt = abs(gen_p.stat().st_mtime - real_p.stat().st_mtime)
    print(f"  real vs generated write times differ by {dt:.0f}s"
          f"{'  !! likely different runs' if dt > 600 else '  (same run)'}")

    real = np.load(real_p)
    gen = np.load(gen_p)
    print()
    describe("real_samples", real)
    describe(gen_p.stem, gen)
    if real.shape[1:] != gen.shape[1:]:
        print(f"  !! (T, D) MISMATCH: real {real.shape[1:]} vs generated {gen.shape[1:]}")
        print("     Different seq_len or dataset between the two files.")
        return

    # ---- (A) divergence, measured in the evaluation space ----------------------
    print("\n--- (A) scale check, in the min-max space the figures use ---")
    lo = real.min(axis=(0, 1), keepdims=True)
    hi = real.max(axis=(0, 1), keepdims=True)
    den = np.where((hi - lo) == 0, 1.0, hi - lo)
    gen_s = (gen - lo) / den                       # real maps to [0, 1] exactly

    outside = np.mean((gen_s < -0.5) | (gen_s > 1.5))
    print(f"  generated range in scaled units : [{np.nanmin(gen_s):.3g}, {np.nanmax(gen_s):.3g}]"
          f"   (real is exactly [0, 1])")
    print(f"  fraction outside [-0.5, 1.5]    : {100 * outside:.2f}%")
    print(f"  std ratio  sd(gen)/sd(real)     : {np.nanstd(gen_s) / np.nanstd((real - lo) / den):.3g}")

    print("\n  per-channel scaled range of generated:")
    for c in range(gen_s.shape[2]):
        v = gen_s[:, :, c]
        flag = "  <-- diverged" if (np.nanmax(np.abs(v)) > 10) else ""
        print(f"    ch {c:<3} [{np.nanmin(v):>10.3g}, {np.nanmax(v):>10.3g}]{flag}")

    print("\n--- verdict ---")
    if not np.isfinite(gen).all():
        print("  (A) NON-FINITE VALUES -> sampler diverged. The model, not the plot.")
    elif outside > 0.01:
        print("  (A) DIVERGED -> generated values far outside the real support.")
        print("      Check the training loss for this run; try --sampling_method ddim,")
        print("      or an earlier checkpoint. Re-plotting will not fix it.")
    else:
        print("  (C) arrays are consistent and on the same scale; the figures are")
        print("      reporting a real property of the model.")


if __name__ == "__main__":
    main()
