import numpy as np
from scipy.ndimage import uniform_filter


def estimate(L, R):
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    H, W = L.shape
    D = 61
    win = 5

    def box(a):
        return uniform_filter(a, size=win, mode='nearest')

    L2 = L * L
    mL = box(L)
    varL = np.maximum(box(L2) - mL * mL, 0.0)

    R2 = R * R
    mR_full = box(R)
    varR_full = np.maximum(box(R2) - mR_full * mR_full, 0.0)

    cost = np.empty((D, H, W), dtype=np.float64)
    eps = 1e-6
    for d in range(D):
        s = 64 - d
        JR = R[:, s:s + W]
        mJ = mR_full[:, s:s + W]
        varJ = varR_full[:, s:s + W]
        cov = box(L * JR) - mL * mJ
        den = np.sqrt(varL * varJ)
        z = np.zeros((H, W), dtype=np.float64)
        ok = den > eps
        z[ok] = cov[ok] / den[ok]
        cost[d] = 1.0 - np.clip(z, -1.0, 1.0)

    P1 = 0.10
    P2 = 0.60

    def path_agg(C, axis, rev):
        A = np.empty_like(C)
        n = C.shape[axis]
        order = range(n - 1, -1, -1) if rev else range(n)
        prev = None
        minprev = None
        for i in order:
            c = C[:, :, i] if axis == 2 else C[:, i, :]
            if prev is None:
                cur = c.copy()
            else:
                up = np.empty_like(prev)
                up[0] = prev[0]
                up[1:] = prev[:-1]
                dn = np.empty_like(prev)
                dn[-1] = prev[-1]
                dn[:-1] = prev[1:]
                m = np.minimum(np.minimum(prev, up + P1), dn + P1)
                m = np.minimum(m, minprev + P2)
                cur = c + m
            if axis == 2:
                A[:, :, i] = cur
            else:
                A[:, i, :] = cur
            prev = cur
            minprev = prev.min(axis=0)
        return A

    S = np.zeros_like(cost)
    S += path_agg(cost, 2, False)
    S += path_agg(cost, 2, True)
    S += path_agg(cost, 1, False)
    S += path_agg(cost, 1, True)

    cy, cx = H // 2, W // 2
    prof = S[:, cy, cx].copy()
    prof -= prof.min()
    b = int(np.argmin(prof))
    d = float(b)
    if 0 < b < D - 1:
        s0 = prof[b - 1]
        s1 = prof[b]
        s2 = prof[b + 1]
        den = s0 + s2 - 2.0 * s1
        if den > 1e-9:
            delta = (s0 - s2) / (2.0 * den)
            d += float(np.clip(delta, -0.5, 0.5))

    return float(np.clip(d, 0.0, 60.0))
