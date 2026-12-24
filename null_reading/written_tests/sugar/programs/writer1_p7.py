# Baseline correction then unmixing: asymmetric least-squares baselines are removed from all spectra; the broad water bands serve as internal brightness standard
import numpy as np
from scipy.linalg import solveh_banded
from scipy.optimize import lsq_linear
from scipy.signal import medfilt


def _als(y, lam=3e4, p=0.02, it=8):
    n = y.size
    d0 = np.full(n, 6.0); d0[[0, -1]] = 1; d0[[1, -2]] = 5
    d1 = np.full(n, -4.0); d1[1] = -2; d1[-1] = -2
    ab = np.zeros((3, n))
    ab[0] = lam; ab[1] = lam * d1
    q = np.ones(n)
    for _ in range(it):
        ab[2] = lam * d0 + q
        z = solveh_banded(ab, q * y, check_finite=False)
        q = np.where(y > z, p, 1 - p)
    return z


def estimate(y, w, P, W):
    S = np.vstack([P, W, y]).astype(float)
    m = medfilt(S[5], 7)
    d = S[5] - m
    s = 1.4826 * np.median(np.abs(d)) + 1e-9
    S[5] = np.where(np.abs(d) > 8 * s, m, S[5])
    # internal standard: median light in the water bands above the dark level
    dark = np.median(S[:, w < 270], axis=1)
    bands = [(1590, 1690), (3080, 3420)]
    I = sum(np.array([np.median(a[(w > l) & (w < h)]) for a in S]) - dark for l, h in bands)
    k = ((w > 390) & (w < 1520)) | ((w > 2820) & (w < 3010))
    C = np.array([a[k] for a in S])
    C -= np.array([_als(a)[k] for a in S])
    A = (C[:4] - C[4]).T
    g, f = 1.0, np.full(4, .2)
    for _ in range(4):
        f = lsq_linear(A, C[5] / g - C[4], bounds=(0, 1)).x
        g = np.clip(I[5] / (I[4] + f @ (I[:4] - I[4])), 0.85, 1.15)
    return np.clip(f, 0, 1)
