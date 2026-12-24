# Robust photon-noise-weighted regression on the whole spectrum: polynomial background, Tukey reweighting against spikes, closure by the water coefficient
import numpy as np


def estimate(y, w, P, W):
    y = np.asarray(y, float)
    k = w > 300
    x = 2 * (w[k] - w[k].min()) / np.ptp(w[k]) - 1
    B = np.polynomial.legendre.legvander(x, 3)
    A = np.column_stack([P[:, k].T, W[k], B * 100.0])
    t = y[k]
    dark = np.median(W[w < 270])
    net = np.maximum(0.5 * (P.mean(0) + W)[k] - dark, 0)
    v = 64.0 + 0.3 * net               # starting guess for the variance
    u = np.ones(t.size)
    for it in range(15):
        q = np.sqrt(u / v)
        c = np.linalg.lstsq(A * q[:, None], t * q, rcond=None)[0]
        r = t - A @ c
        if it < 6:                     # variance line: read noise + slope * light
            lo, hi = net < np.quantile(net, .4), net > np.quantile(net, .7)
            vl = (1.4826 * np.median(np.abs(r[lo]))) ** 2
            vh = (1.4826 * np.median(np.abs(r[hi]))) ** 2
            nl, nh = np.median(net[lo]), np.median(net[hi])
            b = max((vh - vl) / max(nh - nl, 1e-9), 0)
            v = np.maximum(vl - b * nl, 0.2 * vl) + b * net + 1e-9
        z = r / np.sqrt(v) / 4.685
        u = np.where(np.abs(z) < 1, (1 - z ** 2) ** 2, 0)
    return np.clip(c[:4] / max(c[:5].sum(), 0.2), 0, 1)
