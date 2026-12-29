"""
MuJoCo hopper dataset as in TimeGAN and Diffusion-TS: n independent length-`window` rollouts of the 14-dim state from random initial conditions, saved unnormalized
to data/mujoco/mujoco_<window>.npy with shape (n, window, 14).
"""
import os, argparse, numpy as np
os.environ.setdefault("MUJOCO_GL", "egl")


def generate(n_samples=10000, window=24, seed=123):
    from dm_control import suite
    env = suite.load("hopper", "stand")
    physics = env.physics
    var_num = len(physics.data.qpos) + len(physics.data.qvel)

    st0 = np.random.get_state()
    np.random.seed(seed)
    data = np.zeros((n_samples, window, var_num), dtype=np.float32)
    for i in range(n_samples):
        with physics.reset_context():
            physics.data.qpos[:2] = np.random.uniform(0, 0.5, size=2)
            physics.data.qpos[2:] = np.random.uniform(-2, 2, size=physics.data.qpos[2:].shape)
            physics.data.qvel[:]  = np.random.uniform(-5, 5, size=physics.data.qvel.shape)
        for t in range(window):
            data[i, t, :var_num // 2] = physics.data.qpos
            data[i, t, var_num // 2:] = physics.data.qvel
            physics.step()
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{n_samples} rollouts")
    np.random.set_state(st0)
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Generate the canonical MuJoCo hopper dataset at one or more window lengths")
    ap.add_argument("--n", type=int, default=10000,
                    help="Number of independent rollouts (default: 10000, as in TimeGAN)")
    ap.add_argument("--window", type=int, nargs="+", default=[24],
                    help="Rollout length(s); one file per value (default: 24)")
    ap.add_argument("--seed", type=int, default=123,
                    help="Seed for the initial conditions (default: 123)")
    ap.add_argument("--data_dir", type=str, default="data",
                    help="Root data directory; files go to <data_dir>/mujoco/ (default: data)")
    ap.add_argument("--out", type=str, default=None,
                    help="Explicit output path. Only valid with a single --window; "
                         "by default the name is derived as mujoco_<window>.npy")
    a = ap.parse_args()

    if a.out is not None and len(a.window) > 1:
        ap.error("--out cannot be combined with several --window values; "
                 "drop --out and the names are derived automatically.")

    out_dir = os.path.join(a.data_dir, "mujoco")
    os.makedirs(out_dir, exist_ok=True)

    for window in a.window:
        out = a.out or os.path.join(out_dir, f"mujoco_{window}.npy")
        print(f"Generating {a.n} independent hopper rollouts "
              f"(window={window}, seed={a.seed})...")
        data = generate(a.n, window, a.seed)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        np.save(out, data)
        print(f"Saved {data.shape} -> {out}  (raw; pipeline z-scores per feature)")
        print(f"  train with: python train.py --dataset mujoco --seq_len {window} "
              f"--experiment_name mujoco_{window}")
