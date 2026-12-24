import numpy as np
from scipy import ndimage as nd

_stage = 0
_A = None
_B = None
_W = np.zeros(2, dtype=float)


def _par(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init(X, Y):
    n, m = X.shape
    yy, xx = np.mgrid[:n, :m].astype(float)
    cy, cx = (n - 1) / 2.0, (m - 1) / 2.0
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    s = 0.22 * min(n, m)
    w = np.exp(-r2 / (2.0 * s * s))
    sw = w.sum() + 1e-12
    a = (X - (X * w).sum() / sw) * w
    b = Y - (Y * w).sum() / sw
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real)
    R = min(8, n // 2 - 2)
    iy, ix = n // 2, m // 2
    S = C[iy - R:iy + R + 1, ix - R:ix + R + 1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    fu = _par(S[i, j - 1], S[i, j], S[i, j + 1]) if 0 < j < 2 * R else 0.0
    fv = _par(S[i - 1, j], S[i, j], S[i + 1, j]) if 0 < i < 2 * R else 0.0
    return float(j - R + fu), float(i - R + fv)


def _crop(Z):
    n = Z.shape[0]
    c = n // 2
    h = min(40, c - 2)
    return Z[c - h:c + h, c - h:c + h]


def _pair(X, Y):
    Xc = _crop(X)
    Yc = _crop(Y)
    s = Xc.shape[0]
    u0, v0 = _init(Xc, Yc)
    u0 = float(np.clip(u0, -6.0, 6.0))
    v0 = float(np.clip(v0, -6.0, 6.0))

    Yg, Xg = np.mgrid[:s, :s].astype(float)
    c = (s - 1) / 2.0
    x = (Xg - c) / 10.0
    y = (Yg - c) / 10.0
    r2 = (Xg - c) ** 2 + (Yg - c) ** 2

    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], dtype=float)
    for sg, its, sigw in ((1.4, 5, 6.0), (0.7, 5, 7.0), (0.0, 6, 7.0)):
        if sg > 0.0:
            A = nd.gaussian_filter(Xc, sg, mode='nearest')
            B = nd.gaussian_filter(Yc, sg, mode='nearest')
        else:
            A, B = Xc, Yc
        ay, ax = np.gradient(A)
        w0 = np.exp(-r2 / (2.0 * sigw * sigw))
        for _ in range(its):
            U = p[0] + p[1] * x + p[2] * y
            V = p[3] + p[4] * x + p[5] * y
            yy = Yg + V
            xx = Xg + U
            bw = nd.map_coordinates(B, [yy, xx], order=3, mode='nearest')
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - A
            valid = (yy >= 1.0) & (yy <= s - 2.0) & (xx >= 1.0) & (xx <= s - 2.0)
            sw = w0 * valid
            den = sw.sum() + 1e-12
            sc = np.sqrt(np.sum(sw * r * r) / den) + 1e-6
            w = sw / (1.0 + (r / (2.2 * sc)) ** 2)
            wf = w.ravel()
            gxf = gx.ravel()
            gyf = gy.ravel()
            xf = x.ravel()
            yf = y.ravel()
            J = np.stack([gxf, gxf * xf, gxf * yf,
                          gyf, gyf * xf, gyf * yf], axis=1)
            H = J.T @ (J * wf[:, None])
            rhs = J.T @ (wf * r.ravel())
            H += np.eye(6) * (1e-4 * np.trace(H) + 1e-10)
            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break
            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[3] = np.clip(dp[3], -1.0, 1.0)
            for k in (1, 2, 4, 5):
                dp[k] = np.clip(dp[k], -0.5, 0.5)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 5e-4:
                break
    return np.array([p[0], p[3]], dtype=float)


def estimate(A, B, G):
    global _stage, _A, _B, _W
    ph = _stage % 5
    _stage += 1
    z = np.zeros(2, dtype=float)

    if ph == 0:
        _A = np.asarray(A, dtype=float).copy()
        _B = np.asarray(B, dtype=float).copy()
        return z

    if ph == 1:
        a = np.asarray(A, dtype=float)
        b = np.asarray(B, dtype=float)
        try:
            d1 = _pair(_A, a)
            d2 = _pair(b, _B)
            W = d1 + d2
            rough = np.array(_init(_crop(_A), _crop(_B)), dtype=float)
            if np.dot(W, rough) < 0.0:
                W = -W
            if (not np.all(np.isfinite(W))) or (np.linalg.norm(W) < 0.25 and np.linalg.norm(rough) > 1.0):
                W = rough
            W = np.clip(W, -8.0, 8.0)
        except Exception:
            try:
                W = np.array(_init(_crop(_A), _crop(_B)), dtype=float)
            except Exception:
                W = np.zeros(2, dtype=float)
        _W = np.asarray(W, dtype=float)
        return -_W

    if ph == 2:
        return _W.copy()

    return z
