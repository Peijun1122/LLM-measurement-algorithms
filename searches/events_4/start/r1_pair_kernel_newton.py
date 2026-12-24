import numpy as np
# Pairs of events: maximise the same-polarity pair-coincidence sum sum_ij K(dx - w dt) with a Gaussian kernel written in Fourier form (separable matrix products), using analytic gradient and Hessian Newton steps, coarse to fine.
def _powers(z, M):
    P = np.empty((M + 1, z.size), complex); P[0] = 1.0; P[1:] = np.cumprod(np.broadcast_to(z, (M, z.size)), axis=0); return P
def estimate(x, y, t, p):
    tc = t - t.mean(); d = tc @ tc + 1e-18; u, v = (tc @ x) / d, (tc @ y) / d
    if t.size < 16: return float(u), float(v)
    Tm = np.abs(t).max() + 1e-9; M, L = 6, 96.0; k0 = 2.0 * np.pi / L
    mx = np.arange(-M, M + 1)[:, None]; ny = np.arange(0, M + 1)[None, :]; KX = k0 * mx * np.ones_like(ny, dtype=float); KY = k0 * ny * np.ones_like(mx, dtype=float); K2 = KX * KX + KY * KY
    mp = (p > 0).astype(float); mn = 1.0 - mp; t2 = t * t; nk = 2 * M + 1
    for sig in (5.0, 2.5, 1.5, 1.5):
        Wk = np.exp(-0.5 * K2 * sig * sig); Wk[M, 0] = 0.0; X = x - u * t; Y = y - v * t
        Px = _powers(np.exp(-1j * k0 * X), M); Ex = np.concatenate((np.conj(Px[:0:-1]), Px), 0); Ey = _powers(np.exp(-1j * k0 * Y), M)
        big = np.concatenate([Ex * mp, Ex * (mp * t), Ex * (mp * t2), Ex * mn, Ex * (mn * t), Ex * (mn * t2)], 0); Z = (big @ Ey.T).reshape(2, 3, nk, M + 1)
        g1 = np.zeros((nk, M + 1)); h1 = np.zeros((nk, M + 1))
        for q in range(2):
            F, Gm, Hm = Z[q, 0], Z[q, 1], Z[q, 2]; g1 += -2.0 * np.imag(np.conj(F) * Gm); h1 += 2.0 * np.real(np.abs(Gm) ** 2 - np.conj(F) * Hm)
        g1 *= Wk; h1 *= Wk; grad = np.array([np.sum(g1 * KX), np.sum(g1 * KY)])
        Hs = np.array([[np.sum(h1 * KX * KX), np.sum(h1 * KX * KY)], [np.sum(h1 * KX * KY), np.sum(h1 * KY * KY)]]); lam, V = np.linalg.eigh(Hs)
        lam = -np.maximum(np.abs(lam), 1e-6 * np.abs(lam).max() + 1e-300); s = -(V @ ((V.T @ grad) / lam)); nrm = np.hypot(s[0], s[1])
        s = s * min(1.0, (2.0 * sig / Tm) / (nrm + 1e-12)); u += s[0]; v += s[1]
    return float(u), float(v)
