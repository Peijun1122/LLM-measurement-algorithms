import numpy as np
from scipy.ndimage import gaussian_filter


def _local_norm(img, s1=1.0, s2=2.5, eps=6.0):
    m = gaussian_filter(img, s1, mode="nearest")
    d = img - m
    v = gaussian_filter(d * d, s2, mode="nearest")
    return d / (np.sqrt(v) + eps)


def estimate(L, R):
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    H, W = L.shape
    D = 61

    Ln = _local_norm(L)
    Rn = _local_norm(R)
    gL = np.gradient(Ln, axis=1)
    gR = np.gradient(Rn, axis=1)

    tau = 1.2
    C = np.empty((H, W, D), dtype=np.float32)
    xs = np.arange(W)
    for d in range(D):
        cols = xs + 64 - d
        C[:, :, d] = (np.minimum(np.abs(Ln - Rn[:, cols]), tau) +
                      0.5 * np.minimum(np.abs(gL - gR[:, cols]), tau))

    P1 = np.float32(0.08)
    P2 = np.float32(0.50)
    INF = np.float32(1e4)

    S = np.zeros((H, W, D), dtype=np.float32)

    # horizontal forward
    P = np.empty_like(C)
    P[:, 0, :] = C[:, 0, :]
    for x in range(1, W):
        prev = P[:, x - 1, :]
        m = prev.min(axis=1, keepdims=True)
        pm = np.empty_like(prev); pm[:, 0] = INF; pm[:, 1:] = prev[:, :-1]
        pp = np.empty_like(prev); pp[:, -1] = INF; pp[:, :-1] = prev[:, 1:]
        best = np.minimum(np.minimum(prev, pm + P1), np.minimum(pp + P1, m + P2))
        P[:, x, :] = C[:, x, :] + best - m
    S += P

    # horizontal backward
    P = np.empty_like(C)
    P[:, W - 1, :] = C[:, W - 1, :]
    for x in range(W - 2, -1, -1):
        prev = P[:, x + 1, :]
        m = prev.min(axis=1, keepdims=True)
        pm = np.empty_like(prev); pm[:, 0] = INF; pm[:, 1:] = prev[:, :-1]
        pp = np.empty_like(prev); pp[:, -1] = INF; pp[:, :-1] = prev[:, 1:]
        best = np.minimum(np.minimum(prev, pm + P1), np.minimum(pp + P1, m + P2))
        P[:, x, :] = C[:, x, :] + best - m
    S += P

    # vertical forward
    P = np.empty_like(C)
    P[0, :, :] = C[0, :, :]
    for y in range(1, H):
        prev = P[y - 1, :, :]
        m = prev.min(axis=1, keepdims=True)
        pm = np.empty_like(prev); pm[:, 0] = INF; pm[:, 1:] = prev[:, :-1]
        pp = np.empty_like(prev); pp[:, -1] = INF; pp[:, :-1] = prev[:, 1:]
        best = np.minimum(np.minimum(prev, pm + P1), np.minimum(pp + P1, m + P2))
        P[y, :, :] = C[y, :, :] + best - m
    S += P

    # vertical backward
    P = np.empty_like(C)
    P[H - 1, :, :] = C[H - 1, :, :]
    for y in range(H - 2, -1, -1):
        prev = P[y + 1, :, :]
        m = prev.min(axis=1, keepdims=True)
        pm = np.empty_like(prev); pm[:, 0] = INF; pm[:, 1:] = prev[:, :-1]
        pp = np.empty_like(prev); pp[:, -1] = INF; pp[:, :-1] = prev[:, 1:]
        best = np.minimum(np.minimum(prev, pm + P1), np.minimum(pp + P1, m + P2))
        P[y, :, :] = C[y, :, :] + best - m
    S += P

    # light spatial smoothing of the aggregated volume around the centre
    Sw = gaussian_filter(S, sigma=(1.6, 1.6, 0.0), mode="nearest")
    curve = Sw[32, 32, :].astype(np.float64)

    k = int(np.argmin(curve))
    delta = 0.0
    if 0 < k < D - 1:
        im = curve[k - 1]
        i0 = curve[k]
        ip = curve[k + 1]
        den = im - 2.0 * i0 + ip
        if den > 1e-9:
            delta = 0.5 * (im - ip) / den
            delta = float(np.clip(delta, -0.5, 0.5))

    d_est = float(np.clip(float(k) + delta, 0.0, 60.0))
    return d_est
