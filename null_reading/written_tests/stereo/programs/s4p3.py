import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def _pyr(img):
    cur = gaussian_filter(img, 0.8, mode='nearest')
    levels = {1: cur}
    s = 2
    while s <= 8:
        cur = gaussian_filter(cur, 1.0, mode='nearest')[::2, ::2]
        levels[s] = cur
        s *= 2
    return levels


def estimate(L, R):
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    pL = _pyr(L)
    pR = _pyr(R)
    d = None

    for s in (8, 4, 2, 1):
        Lm = pL[s]
        Rm = pR[s]
        h, w = Lm.shape
        shift = 64.0 / s
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        cy = (Lm.shape[0] - 1) / 2.0
        cx = (w - 1) / 2.0
        sig = max(1.5, 12.0 / s)
        W = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sig * sig))
        W /= W.sum()
        gx = np.gradient(Rm, axis=1)

        def warp(arr, ds):
            return map_coordinates(arr, [yy, xx + shift - ds / s],
                                   order=1, mode='nearest')

        def cost(dv):
            Rw = warp(Rm, dv)
            mL = np.sum(W * Lm)
            mR = np.sum(W * Rw)
            Lc = Lm - mL
            Rc = Rw - mR
            den = np.sum(W * Rc * Rc)
            a = np.sum(W * Lc * Rc) / den if den > 1e-6 else 1.0
            a = float(np.clip(a, 0.25, 4.0))
            e = Lc - a * Rc
            c = 2.0 * np.median(np.abs(e)) + 1.0
            return np.sum(W * np.minimum(e * e, c * c))

        if d is None:
            cand = np.arange(0.0, 61.0, 2.0)
            costs = np.array([cost(v) for v in cand])
            d = float(cand[int(np.argmin(costs))])

        nit = 10 if s == 1 else 6
        for _ in range(nit):
            Rw = warp(Rm, d)
            Gxw = warp(gx, d)
            mL = np.sum(W * Lm)
            mR = np.sum(W * Rw)
            Lc = Lm - mL
            Rc = Rw - mR
            den = np.sum(W * Rc * Rc)
            a = np.sum(W * Lc * Rc) / den if den > 1e-6 else 1.0
            a = float(np.clip(a, 0.25, 4.0))
            e = Lc - a * Rc
            c = 2.0 * np.median(np.abs(e)) + 1.0
            wr = W / (1.0 + (e / c) ** 2)
            g = a * Gxw
            den2 = np.sum(wr * g * g)
            if den2 / max(np.sum(wr), 1e-12) < 1e-4:
                break
            delta = -np.sum(wr * g * e) / den2
            delta = float(np.clip(delta, -0.6, 0.6))
            d = float(np.clip(d + delta * s, 0.0, 60.0))
            if abs(delta) < 1e-4:
                break

    return float(np.clip(d, 0.0, 60.0))
