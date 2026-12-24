# Bayesian linear model: Gaussian-process smooth background, brightness drift and axis shift are nuisance terms with priors; posterior mean under the fractions' bounds
import numpy as np
from scipy.optimize import lsq_linear


def estimate(y, w, P, W):
    y = np.asarray(y, float)
    k = w > 330
    dark = np.median(W[w < 270])
    Pk, Wk, t = P[:, k] - dark, W[k] - dark, y[k] - dark
    x = (w[k] - w[k].min()) / np.ptp(w[k])
    J = 12
    C = np.cos(np.pi * np.outer(x, np.arange(J)))
    ell = 0.25                                    # smoothness, share of the axis
    level = 0.05 * np.mean(Wk) + 3.0              # expected background size
    sd = level * np.exp(-0.25 * (np.pi * np.arange(J) * ell) ** 2 / 2) + 1e-3 * level
    D = (Pk - Wk).T
    v = 64 + 0.3 * np.maximum(Pk.mean(0), 0)
    f = np.full(4, 0.2)
    u = np.ones(t.size)
    ps = np.r_[np.full(4, 1.0), 0.04, 0.4, np.ones(J)]     # prior widths
    pm = np.r_[np.full(4, 0.2), np.zeros(2 + J)]
    lo = np.r_[np.zeros(4), np.full(2 + J, -np.inf)]
    hi = np.r_[np.ones(4), np.full(2 + J, np.inf)]
    for it in range(8):
        mix = Wk + D @ f                          # current mixture for gain and shift
        A = np.column_stack([D, mix, np.gradient(mix), C * sd])
        q = np.sqrt(u / v)
        M = np.vstack([A * q[:, None], np.diag(1 / ps)])
        b = np.r_[(t - Wk) * q, pm / ps]
        H = np.linalg.cholesky(M.T @ M).T         # compress to a small problem
        z = np.linalg.solve(H.T, M.T @ b)
        th = lsq_linear(H, z, bounds=(lo, hi)).x
        r = t - Wk - A @ th
        # D*f carries gain error too: gain multiplies the whole mixture
        f = np.clip(th[:4], 0, 1)
        e = r / np.sqrt(v)
        s2 = (1.4826 * np.median(np.abs(e))) ** 2 + 1e-9
        v = v * s2
        e2 = e ** 2 / s2
        u = np.where(e2 > 25, 0, 5.0 / (4 + e2))  # Student-t weights
    return f
