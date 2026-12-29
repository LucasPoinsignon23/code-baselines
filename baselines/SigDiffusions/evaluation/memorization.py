"""Median nearest-neighbour distance generated->train, divided by train->train (non-overlapping windows)."""
import sys, numpy as np
base, T, iid = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "mujoco"
R = np.load(f"{base}/real_samples.npy").astype(np.float32); R = R.reshape(len(R), -1)       # training windows, in time order
G = np.load(f"{base}/generated_samples.npy").astype(np.float32); G = G.reshape(len(G), -1)
r2 = (R ** 2).sum(1)
def nn(Q, rows=None):  # distance from each row of Q to its nearest training window (excluding overlapping ones if rows given)
    out = np.empty(len(Q), np.float32)
    for s in range(0, len(Q), 256):
        q = Q[s:s + 256]
        d2 = (q ** 2).sum(1)[:, None] + r2[None] - 2 * q @ R.T
        if rows is not None:
            d2[np.abs(np.arange(len(R))[None] - rows[s:s + 256, None]) < (1 if iid else T)] = np.inf
        out[s:s + 256] = np.sqrt(np.maximum(d2.min(1), 0))
    return out
rng = np.random.default_rng(0)
ig = rng.choice(len(G), min(2000, len(G)), replace=False)
ir = rng.choice(len(R), min(2000, len(R)), replace=False)
dg, dr = np.median(nn(G[ig])), np.median(nn(R[ir], ir))
print(f"Memorization: median NN distance generated->train {dg:.3f} | train->train (non-overlapping) {dr:.3f} | ratio {dg / dr:.3f}")
