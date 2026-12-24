import numpy as np
from scipy import ndimage as nd

CX = 63.5
CY = 63.5
RAD = 12
SIGWIN = 9.5


def _prep(A, G):
    A = np.asarray(A, float)
    G = np.asarray(G, float)
    R = A - G
    keep = (A != G)
    if np.count_nonzero(keep) < 64:
        keep = np.ones(A.shape, bool)
    v = R[keep]
    med = float(np.median(v))
    R = R - med
    R[~keep] = 0.0
    mad = 1.4826 * float(np.median(np.abs(v - med)))
    if mad <= 1e-9:
        p = R[R > 0.0]
        mad = 0.15 * float(np.median(p)) if p.size > 16 else 1.0
    return R, max(mad, 1e-6)


def _corr_centroid(RA, RB, sig):
    PA = np.maximum(RA - 0.25 * sig, 0.0)
    PB = np.maximum(RB - 0.25 * sig, 0.0)

    n = PA.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    g = np.exp(-((X - CX) ** 2 + (Y - CY) ** 2) /
               (2.0 * SIGWIN * SIGWIN))
    PA *= g

    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(PA)) *
                     np.fft.fft2(PB)).real
    )
    # Very light smoothing suppresses isolated correlation noise without
    # shifting the centroid of symmetric particle-autocorrelation peaks.
    C = nd.gaussian_filter(C, 0.55, mode='nearest')

    c = n // 2
    S = C[c - RAD:c + RAD + 1, c - RAD:c + RAD + 1]
    base = float(np.median(S))
    T = S - base
    mx = float(np.max(T))
    if not np.isfinite(mx) or mx <= 1e-12:
        return 0.0, 0.0

    mad = 1.4826 * float(np.median(np.abs(T)))
    thr = max(2.2 * mad, 0.075 * mx)
    thr = min(thr, 0.30 * mx)
    W = np.maximum(T - thr, 0.0)
    sw = float(W.sum())
    if sw <= 1e-12:
        j, i = np.unravel_index(np.argmax(S), S.shape)
        return float(i - RAD), float(j - RAD)

    idx = np.arange(-RAD, RAD + 1, dtype=float)
    u = float((W.sum(axis=0) * idx).sum() / sw)
    v = float((W.sum(axis=1) * idx).sum() / sw)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return u, v


def estimate(A, B, G):
    RA, sA = _prep(A, G)
    RB, sB = _prep(B, G)
    sig = max(sA, sB)

    u1, v1 = _corr_centroid(RA, RB, sig)
    u2, v2 = _corr_centroid(RB, RA, sig)

    # Exact time-reversal antisymmetry: f(B,A) = -f(A,B).
    u = 0.5 * (u1 - u2)
    v = 0.5 * (v1 - v2)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))
