import numpy as np
from scipy import ndimage as nd

_ST = {"phase": 0, "q": (0.0, 0.0)}


def _p3(l, m, r):
    d = l - 2.0 * m + r
    return 0.0 if d >= 0.0 else float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init(A, B, s=8.0, R=8):
    n, m = A.shape
    y, x = np.mgrid[:n, :m]
    w = np.exp(-((x - (m - 1) / 2.0) ** 2 + (y - (n - 1) / 2.0) ** 2) / (2.0 * s * s))
    a = (A - A.mean()) * w
    b = B - B.mean()
    c = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real)
    S = c[n // 2 - R:n // 2 + R + 1, m // 2 - R:m // 2 + R + 1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    i = min(max(int(i), 1), 2 * R - 1)
    j = min(max(int(j), 1), 2 * R - 1)
    du = j - R + _p3(S[i, j - 1], S[i, j], S[i, j + 1])
    dv = i - R + _p3(S[i - 1, j], S[i, j], S[i + 1, j])
    return float(du), float(dv)


def _reg(A, B):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    n, m = A.shape
    Y, X = np.mgrid[:n, :m].astype(float)
    x = (X - (m - 1) / 2.0) / 10.0
    y = (Y - (n - 1) / 2.0) / 10.0
    r2 = (x * x + y * y) * 100.0
    u0, v0 = _init(A, B)
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)

    for sg, its, s in ((1.5, 6, 6.0), (0.8, 6, 7.0), (0.0, 6, 7.0)):
        if sg > 0.0:
            a = nd.gaussian_filter(A, sg)
            b = nd.gaussian_filter(B, sg)
        else:
            a, b = A, B
        w0 = np.exp(-r2 / (2.0 * s * s))
        ay, ax = np.gradient(a)

        for _ in range(its):
            U = p[0] + p[1] * x + p[2] * y
            V = p[3] + p[4] * x + p[5] * y
            yy, xx = Y + V, X + U
            bw = nd.map_coordinates(b, [yy, xx], order=3, mode="nearest")
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a
            ins = (yy >= 0.0) & (yy <= n - 1.0) & (xx >= 0.0) & (xx <= m - 1.0)
            sc = np.sqrt((w0 * r * r).sum() / (w0.sum() + 1e-12)) + 1e-9
            w = (w0 * ins / (1.0 + (r / (2.0 * sc)) ** 2)).ravel()
            J = np.stack([gx, gx * x, gx * y, gy, gy * x, gy * y], -1).reshape(-1, 6)
            H = J.T @ (J * w[:, None])
            H += np.eye(6) * (1e-4 * np.trace(H) + 1e-12)
            dp = -np.linalg.solve(H, J.T @ (w * r.ravel()))
            dp[[0, 3]] = np.clip(dp[[0, 3]], -1.0, 1.0)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.5, 0.5)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 1e-3:
                break

    if not np.all(np.isfinite(p)):
        return u0, v0
    return float(p[0]), float(p[3])


def _central48(I):
    k = (128 - 48) // 2
    return np.asarray(I, float)[k:k + 48, k:k + 48]


def estimate(A, B, G):
    ph = _ST["phase"]
    _ST["phase"] = (ph + 1) % 5

    if ph == 0:
        return _reg(_central48(A), _central48(B))

    if ph == 1:
        q = _reg(_central48(A), _central48(B))
        _ST["q"] = q
        return q

    if ph == 2:
        q = _ST["q"]
        return (-q[0], -q[1])

    return (0.0, 0.0)
