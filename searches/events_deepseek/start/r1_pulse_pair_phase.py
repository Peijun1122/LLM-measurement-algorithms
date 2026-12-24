import numpy as np
# Doppler pulse-pair estimator: each low spatial Fourier mode of the event image rotates in phase at rate -k.w between consecutive time slices; w is a closed-form least-squares fit to the lag-one autocorrelation phases (re-warped twice).
def _hann(s): return np.where(np.abs(s) < 1.0, 0.5 * (1.0 + np.cos(np.pi * s)), 0.0)
def _powers(z, M):
    P = np.empty((M + 1, z.size), complex); P[0] = 1.0; P[1:] = np.cumprod(np.broadcast_to(z, (M, z.size)), axis=0); return P
def estimate(x, y, t, p):
    n = t.size; tc = t - t.mean(); d = tc @ tc + 1e-18; u, v = (tc @ x) / d, (tc @ y) / d
    if n < 16: return float(u), float(v)
    Tm = np.abs(t).max() + 1e-9; B = 10; dtb = 2.0 * Tm / B
    b = np.clip(((t + Tm) / (2.0 * Tm) * B).astype(np.int64), 0, B - 1); g = b * 2 + (p > 0)
    o = np.argsort(g, kind="stable"); x, y, t, g = x[o], y[o], t[o], g[o]
    edges = np.concatenate(([0], np.cumsum(np.bincount(g, minlength=2 * B))))
    M, L, R = 4, 64.0, 48.0; k0 = 2.0 * np.pi / L
    mx = np.arange(-M, M + 1)[:, None]; ny = np.arange(0, M + 1)[None, :]
    KX = k0 * mx * np.ones_like(ny); KY = k0 * ny * np.ones_like(mx); keep = ~((ny == 0) & (mx <= 0))
    for _ in range(3):
        X = x - u * t; Y = y - v * t; w = _hann(X / R) * _hann(Y / R)
        Px = _powers(np.exp(-1j * k0 * X), M); Ex = np.concatenate((np.conj(Px[:0:-1]), Px), 0) * w; Ey = _powers(np.exp(-1j * k0 * Y), M)
        F = np.zeros((B, 2, 2 * M + 1, M + 1), complex)
        for gi in range(2 * B):
            s0, s1 = edges[gi], edges[gi + 1]
            if s1 > s0: F[gi // 2, gi % 2] = Ex[:, s0:s1] @ Ey[:, s0:s1].T
        R1 = (F[1:] * np.conj(F[:-1])).sum(axis=(0, 1)); W = np.abs(R1) * keep; kw = -np.angle(R1) / dtb
        A = np.array([[np.sum(W * KX * KX), np.sum(W * KX * KY)], [np.sum(W * KX * KY), np.sum(W * KY * KY)]])
        r = np.array([np.sum(W * KX * kw), np.sum(W * KY * kw)]); A = A + (1e-9 * np.trace(A) + 1e-30) * np.eye(2)
        s = np.linalg.solve(A, r); nrm = np.hypot(s[0], s[1]); s = s * min(1.0, 1500.0 / (nrm + 1e-12)); u += s[0]; v += s[1]
    return float(u), float(v)
