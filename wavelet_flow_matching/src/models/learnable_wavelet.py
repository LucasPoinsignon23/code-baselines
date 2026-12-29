"""
Learnable orthonormal wavelet. The filter bank is written as a product of rotations R(phi_0), ..., R(phi_{M-1}) (lattice form), with phi_i = phi_init_i + a_i and the last angle
chosen so that sum(phi) stays at pi/4: a = 0 is the pywt wavelet used at init and the first vanishing moment always holds.
"""

import math
import numpy as np
import torch
import torch.nn as nn


def _rot(t: float) -> np.ndarray:
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, s], [-s, c]])


def _lattice_filters_np(phis: np.ndarray, h1_sign: float):
    P = _rot(phis[0])[None, :, :]                       # (deg+1, 2, 2)
    for t in phis[1:]:
        d = P.shape[0]
        Q = np.zeros((d + 1, 2, 2))
        Q[:d, 0, :] = P[:, 0, :]                          # row 1: unchanged
        Q[1:, 1, :] = P[:, 1, :]                          # row 2: delayed by z^-1
        P = np.einsum("ab,kbc->kac", _rot(t), Q)
    h0 = P[:, 0, :].reshape(-1)
    h1 = h1_sign * P[:, 1, :].reshape(-1)
    return h0, h1


def wavelet_lattice_angles(wavelet: str, atol: float = 1e-8):
    """Lattice angles (phi_init, h1_sign) of a pywt orthogonal wavelet, by peeling its polyphase matrix."""
    import pywt

    w = pywt.Wavelet(wavelet)
    if not w.orthogonal:
        raise ValueError(
            f"wavelet '{wavelet}' is not orthogonal; the rotation lattice only "
            f"parametrizes orthonormal filter banks (db*, sym*, coif*, ...). "
            f"Biorthogonal wavelets (bior*/rbio*) are not supported when "
            f"wavelet.learnable=true.")
    h0 = np.asarray(w.dec_lo, dtype=np.float64)[::-1].copy()
    h1 = np.asarray(w.dec_hi, dtype=np.float64)[::-1].copy()
    F = len(h0)
    if F % 2 != 0 or F < 2:
        raise ValueError(f"filter length must be even and >= 2, got {F}")
    M = F // 2

    E = np.zeros((M, 2, 2))
    E[:, 0, :] = h0.reshape(M, 2)
    E[:, 1, :] = h1.reshape(M, 2)

    # det E(z) = h1_sign * z^-(M-1); flip row 2 so that det = +z^-(M-1)
    det = np.zeros(2 * M - 1)
    for k in range(M):
        for m in range(M):
            det[k + m] += E[k, 0, 0] * E[m, 1, 1] - E[k, 0, 1] * E[m, 1, 0]
    lead = det[M - 1]
    off = np.max(np.abs(np.delete(det, M - 1))) if M > 1 else 0.0
    if abs(abs(lead) - 1.0) > 1e-6 or off > 1e-6:
        raise ValueError(f"'{wavelet}' does not form a paraunitary pair "
                         f"(det leading={lead:.3e}, off-terms={off:.3e})")
    h1_sign = float(np.sign(lead))
    E[:, 1, :] *= h1_sign

    # peel one rotation at a time, i.e. E = R(phi_m) D(z) E'
    phis = np.zeros(M)
    for m in range(M - 1, 0, -1):
        j = int(np.argmax(np.abs(E[m]).sum(axis=0)))
        th = math.atan2(E[m][0, j], E[m][1, j])
        phis[m] = th
        E = np.einsum("ab,kbc->kac", _rot(th).T, E[: m + 1])
        if max(np.max(np.abs(E[m, 0, :])), np.max(np.abs(E[0, 1, :]))) > 1e-6:
            raise ValueError(f"lattice peeling failed for '{wavelet}' at stage {m}")
        E2 = np.zeros((m, 2, 2))
        E2[:, 0, :] = E[:m, 0, :]
        E2[:, 1, :] = E[1:, 1, :]
        E = E2
    phis[0] = math.atan2(E[0][0, 1], E[0][0, 0])

    # put angles into (-pi/2, pi/2], R(t + pi) = -R(t), so fix the sign on the last one
    wraps = np.round(phis / math.pi)
    phis = phis - math.pi * wraps
    if int(np.sum(wraps)) % 2 != 0:
        phis[-1] += math.pi

    r0, r1 = _lattice_filters_np(phis, h1_sign)
    err = max(np.max(np.abs(r0 - h0)), np.max(np.abs(r1 - h1)))
    if err > atol:
        raise AssertionError(f"lattice angles for '{wavelet}' reproduce the filters "
                             f"only to {err:.2e} (> {atol:.0e})")
    return phis, h1_sign


def _dwt_level_basis(L: int, filt_len: int, mode: str):
    import pywt

    eye = np.eye(L)
    taps = []
    for k in range(filt_len):
        e = np.zeros(filt_len); e[k] = 1.0
        wav = pywt.Wavelet("delta", filter_bank=[e, e, e, e])
        cA, _ = pywt.dwt(eye, wav, mode=mode, axis=0)
        taps.append(cA)
    basis = np.stack(taps, axis=0)[::-1].copy()
    return basis, basis.shape[1]


class LearnableWaveletTransform(nn.Module):

    def __init__(self, seq_len: int, levels: int, mode: str = "symmetric",
                 wavelet: str = "db2", trainable: bool = True, dtype=torch.float32):
        super().__init__()
        mode = str(mode)
        if mode not in ("symmetric", "periodization"):
            raise ValueError(f"mode must be 'symmetric' or 'periodization', got '{mode}'")
        self.mode = mode
        self.seq_len = int(seq_len)
        self.levels = int(levels)
        self.wavelet = str(wavelet)
        self._dtype = dtype

        phi_init, h1_sign = wavelet_lattice_angles(self.wavelet)
        self.filt_len = 2 * len(phi_init)               # 2M
        self.num_stages = len(phi_init)                 # M rotations
        self.h1_sign = float(h1_sign)
        self.register_buffer("phi_init", torch.tensor(phi_init, dtype=dtype))

        # M-1 free angles, a = 0 is the init wavelet
        self.a = nn.Parameter(torch.zeros(self.num_stages - 1, dtype=dtype),
                              requires_grad=bool(trainable))

        cur = self.seq_len
        bases, level_dims = [], []
        for _ in range(self.levels):
            if mode == "periodization" and cur % 2 != 0:
                raise ValueError(f"periodization needs even level lengths; got {cur}. "
                                 f"Use seq_len divisible by 2**levels.")
            b, out_len = _dwt_level_basis(cur, self.filt_len, mode)
            bases.append(torch.tensor(b, dtype=dtype))
            level_dims.append(out_len)
            cur = out_len
        self._n_levels = len(bases)
        for i, b in enumerate(bases):
            self.register_buffer(f"_basis_{i}", b)

        approx_len = cur
        self.coeff_level_dims = [approx_len] + level_dims[::-1]   # [cA_L, cD_L, ..., cD_1]
        self.level_start_indices = [0] + list(np.cumsum(self.coeff_level_dims[:-1]))
        self.total_coeffs = int(sum(self.coeff_level_dims))
        self.orthonormal = (mode == "periodization")

    def angles(self) -> torch.Tensor:
        phi = self.phi_init.clone()
        if self.num_stages > 1:
            phi = torch.cat([self.phi_init[:-1] + self.a,
                               (self.phi_init[-1] - self.a.sum()).reshape(1)])
        return phi

    def _filters(self):
        phi = self.angles()
        c, s = torch.cos(phi), torch.sin(phi)
        P = torch.stack([torch.stack([c[0], s[0]]),
                         torch.stack([-s[0], c[0]])]).unsqueeze(0)
        for i in range(1, self.num_stages):
            row0 = torch.cat([P[:, 0:1, :], torch.zeros(1, 1, 2, dtype=P.dtype,
                                                        device=P.device)], dim=0)
            row1 = torch.cat([torch.zeros(1, 1, 2, dtype=P.dtype, device=P.device),
                              P[:, 1:2, :]], dim=0)
            Q = torch.cat([row0, row1], dim=1)
            Ri = torch.stack([torch.stack([c[i], s[i]]),
                              torch.stack([-s[i], c[i]])])
            P = torch.einsum("ab,kbc->kac", Ri, Q)
        h0 = P[:, 0, :].reshape(-1)
        h1 = self.h1_sign * P[:, 1, :].reshape(-1)
        return h0, h1

    def analysis_matrix(self) -> torch.Tensor:
        h0, h1 = self._filters()
        a_map = torch.eye(self.seq_len, dtype=h0.dtype, device=h0.device)
        detail_maps = []
        for i in range(self._n_levels):
            basis = getattr(self, f"_basis_{i}")
            A_lo = torch.einsum("k,knj->nj", h0, basis)
            A_hi = torch.einsum("k,knj->nj", h1, basis)
            detail_maps.append(A_hi @ a_map)
            a_map = A_lo @ a_map
        return torch.cat([a_map] + detail_maps[::-1], dim=0)      # [cA_L, cD_L, ..., cD_1]

    def synthesis_matrix(self) -> torch.Tensor:
        W = self.analysis_matrix()
        if self.orthonormal:
            return W.transpose(0, 1)
        return torch.linalg.pinv(W)

    def forward_dwt(self, signal: torch.Tensor) -> torch.Tensor:
        W = self.analysis_matrix().to(signal.dtype)
        return torch.einsum("ct,btf->bcf", W, signal)

    def inverse_dwt(self, coeffs: torch.Tensor) -> torch.Tensor:
        S = self.synthesis_matrix().to(coeffs.dtype)
        return torch.einsum("tc,bcf->btf", S, coeffs)

    @torch.no_grad()
    def current_angles_deg(self):
        return [float(t) * 180.0 / math.pi for t in self.angles()]

    @staticmethod
    def self_check(seq_len=24, levels=3, mode="symmetric", wavelet="db2", atol=1e-8):
        import pywt

        m = LearnableWaveletTransform(seq_len, levels, mode=mode, wavelet=wavelet,
                                      trainable=False, dtype=torch.float64)
        x = torch.randn(3, seq_len, 2, dtype=torch.float64)
        coeffs = m.forward_dwt(x)
        ref = np.zeros_like(coeffs.numpy())
        for b in range(x.shape[0]):
            for f in range(x.shape[2]):
                cs = pywt.wavedec(x[b, :, f].numpy(), wavelet, level=levels, mode=mode)
                ref[b, :, f] = np.concatenate([c.flatten() for c in cs])
        fwd_err = float(np.max(np.abs(coeffs.numpy() - ref)))
        rec_err = float(np.max(np.abs(m.inverse_dwt(coeffs).numpy() - x.numpy())))
        ok = (fwd_err < atol) and (rec_err < atol)
        print(f"[self_check wavelet={wavelet} mode={mode} L={seq_len} lv={levels}] "
              f"forward vs pywt: {fwd_err:.2e} | reconstruction: {rec_err:.2e} | "
              f"free angles: {m.num_stages - 1} | orthonormal={m.orthonormal} | "
              f"{'OK' if ok else 'FAIL'}")
        return ok
