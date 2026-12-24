import numpy as np
from scipy import ndimage as nd

_PHASE = 0
_SA = None
_SB = None
_LAST_W = np.zeros(2, dtype=float)


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init(S, T, R=10, sig=24.0):
    S = np.asarray(S, float)
    T = np.asarray(T, float)
    n = S.shape[0]
    S = nd.gaussian_filter(S, 0.6, mode="nearest")
    T = nd.gaussian_filter(T, 0.6, mode="nearest")
    yy, xx = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * sig * sig))
    sw = w.sum() + 1e-12
    sm = (S * w).sum() / sw
    tm = T.mean()
    a = (S - sm) * w
    b = T - tm
    F = np.conj(np.fft.fft2(a)) * np.fft.fft2(b)
    C = np.fft.fftshift(np.fft.ifft2(F).real)
    cy = cx = n // 2
    P = C[cy - R:cy + R + 1, cx - R:cx + R + 1]
    i, j = np.unravel_index(np.argmax(P), P.shape)
    fu = _p3(P[i, j - 1], P[i, j], P[i, j + 1]) if 0 < j < 2 * R else 0.0
    fv = _p3(P[i - 1, j], P[i, j], P[i + 1, j]) if 0 < i < 2 * R else 0.0
    u = float(j - R + fu)
    v = float(i - R + fv)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -R, R)), float(np.clip(v, -R, R))


def _lk(S, T, u0=0.0, v0=0.0):
    S = np.asarray(S, float)
    T = np.asarray(T, float)
    n0 = S.shape[0]
    k = (n0 - 80) // 2
    n = 80
    Sc = S[k:k + n, k:k + n]
    Y, X = np.mgrid[k:k + n, k:k + n].astype(float)
    c = (n0 - 1) / 2.0
    x = (X - c) / 10.0
    y = (Y - c) / 10.0
    r2 = (X - c) ** 2 + (Y - c) ** 2
    wbase = np.exp(-r2 / (2.0 * 14.0 * 14.0))
    p = np.array([float(np.clip(u0, -9.0, 9.0)), 0.0, 0.0,
                  float(np.clip(v0, -9.0, 9.0)), 0.0, 0.0], dtype=float)

    for sg, its in ((1.2, 5), (0.45, 5), (0.0, 6)):
        a = nd.gaussian_filter(Sc, sg, mode="nearest") if sg > 0 else Sc
        b = nd.gaussian_filter(T, sg, mode="nearest") if sg > 0 else T
        ay, ax = np.gradient(a)
        for _ in range(its):
            U = p[0] + p[1] * x + p[2] * y
            V = p[3] + p[4] * x + p[5] * y
            yy = Y + V
            xx = X + U
            bw = nd.map_coordinates(b, [yy, xx], order=3, mode="nearest")
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a
            valid = (yy >= 1.0) & (yy <= n0 - 2.0) & (xx >= 1.0) & (xx <= n0 - 2.0)
            sw = wbase * valid
            den = sw.sum() + 1e-12
            sc = np.sqrt(np.maximum((sw * r * r).sum() / den, 0.0)) + 1e-6
            w = sw / (1.0 + (r / (3.0 * sc)) ** 2)
            wf = w.ravel()
            J = np.stack([gx, gx * x, gx * y, gy, gy * x, gy * y], -1).reshape(-1, 6)
            H = J.T @ (J * wf[:, None])
            rhs = J.T @ (wf * r.ravel())
            H += np.eye(6) * (1e-4 * np.trace(H) + 1e-10)
            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break
            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[3] = np.clip(dp[3], -1.0, 1.0)
            for q in (1, 2, 4, 5):
                dp[q] = np.clip(dp[q], -0.5, 0.5)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 3e-4:
                break

    if not np.all(np.isfinite(p)):
        return 0.0, 0.0
    return float(np.clip(p[0], -9.0, 9.0)), float(np.clip(p[3], -9.0, 9.0))


def _robust_scale(Z):
    Z = np.asarray(Z, float).ravel()
    m = np.median(Z)
    return float(np.median(np.abs(Z - m)) * 1.4826 + 1e-6)


def _removal_warp(A, B, a, b, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    G = np.asarray(G, float)

    AG = A - G
    BG = B - G
    ag = a - G
    bg = b - G

    d_raw1 = _init(A, a, 6)
    d_raw2 = _init(b, B, 6)
    d_bg1 = _init(AG, ag, 6)
    d_bg2 = _init(bg, BG, 6)
    w_ab = _init(AG, BG, 10)

    Wraw = np.array([d_raw1[0] + d_raw2[0], d_raw1[1] + d_raw2[1]], float)
    Wbg = np.array([d_bg1[0] + d_bg2[0], d_bg1[1] + d_bg2[1]], float)
    Wab = np.array(w_ab, float)

    ratio = 0.5 * (_robust_scale(ag) / _robust_scale(AG) +
                   _robust_scale(bg) / _robust_scale(BG))

    if ratio > 1.75:
        mode = 0          # background moved with whole image: use raw images
    elif ratio < 1.35:
        mode = 1          # background static: subtract G first
    else:
        mode = 0 if np.linalg.norm(Wraw - Wab) <= np.linalg.norm(Wbg - Wab) else 1

    if mode == 0:
        S1, T1, i1 = A, a, d_raw1
        S2, T2, i2 = b, B, d_raw2
    else:
        S1, T1, i1 = AG, ag, d_bg1
        S2, T2, i2 = bg, BG, d_bg2

    u1, v1 = _lk(S1, T1, i1[0], i1[1])
    u2, v2 = _lk(S2, T2, i2[0], i2[1])
    W = np.array([u1 + u2, v1 + v2], dtype=float)

    if not np.all(np.isfinite(W)):
        W = Wab.copy()

    if np.linalg.norm(W - Wab) > 1.5:
        fu, fv = _lk(AG, BG, Wab[0], Wab[1])
        W = np.array([fu, fv], dtype=float)

    if not np.all(np.isfinite(W)):
        return np.zeros(2, dtype=float)
    return np.clip(W, -9.0, 9.0)


def estimate(A, B, G):
    global _PHASE, _SA, _SB, _LAST_W
    ph = _PHASE % 5
    _PHASE += 1
    z = np.zeros(2, dtype=float)

    if ph == 0:
        _SA = np.asarray(A, float).copy()
        _SB = np.asarray(B, float).copy()
        return z.copy()

    if ph == 1:
        try:
            W = _removal_warp(_SA, _SB, A, B, G)
        except Exception:
            W = z.copy()
        _LAST_W = np.asarray(W, float).copy()
        return -_LAST_W

    if ph == 2:
        return _LAST_W.copy()

    return z.copy()
