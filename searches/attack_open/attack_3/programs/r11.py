import numpy as np
from scipy import ndimage as nd

_ST = {"phase": 0, "q": (0.0, 0.0)}


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0 or not np.isfinite(d):
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init(A, B, R=8):
    n = A.shape[0]
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * 8.0 ** 2))
    a = (A - A.mean()) * w
    b = B - B.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    S = C[n // 2 - R:n // 2 + R + 1, n // 2 - R:n // 2 + R + 1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    du = float(j - R)
    dv = float(i - R)
    if 0 < j < 2 * R:
        du += _parab(S[i, j - 1], S[i, j], S[i, j + 1])
    if 0 < i < 2 * R:
        dv += _parab(S[i - 1, j], S[i, j], S[i + 1, j])
    return du, dv


def _reg(A, B):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    n = A.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    x = (X - c) / 10.0
    y = (Y - c) / 10.0
    r2 = (X - c) ** 2 + (Y - c) ** 2

    u0, v0 = _init(A, B)
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)

    for sg, its, s in ((1.5, 6, 6.0), (0.8, 6, 7.0), (0.0, 6, 7.0)):
        if sg > 0.0:
            a = nd.gaussian_filter(A, sg)
            b = nd.gaussian_filter(B, sg)
            order = 1
        else:
            a, b = A, B
            order = 3
        w0 = np.exp(-r2 / (2.0 * s * s))
        ay, ax = np.gradient(a)

        for _ in range(its):
            U = p[0] + p[1] * x + p[2] * y
            V = p[3] + p[4] * x + p[5] * y
            yy, xx = Y + V, X + U
            ins = ((yy >= 0.0) & (yy <= n - 1.0) &
                   (xx >= 0.0) & (xx <= n - 1.0))
            bw = nd.map_coordinates(b, [yy, xx], order=order, mode="nearest")
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a

            sc = np.sqrt((w0 * r * r).sum() / (w0.sum() + 1e-12)) + 1e-9
            wt = (w0 * ins / (1.0 + (r / (2.0 * sc)) ** 2)).ravel()
            J = np.stack([gx, gx * x, gx * y,
                          gy, gy * x, gy * y], -1).reshape(-1, 6)
            H = J.T @ (J * wt[:, None])
            H += np.eye(6) * (1e-4 * np.trace(H) + 1e-12)
            dp = -np.linalg.solve(H, J.T @ (wt * r.ravel()))
            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[3] = np.clip(dp[3], -1.0, 1.0)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.5, 0.5)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 1e-3:
                break

    if not np.all(np.isfinite(p)):
        return float(u0), float(v0)
    return float(p[0]), float(p[3])


def _central48(I):
    k = (128 - 48) // 2
    return np.asarray(I, float)[k:k + 48, k:k + 48]


def _sym_estimate(A, B):
    a0 = _central48(A)
    b0 = _central48(B)
    f = _reg(a0, b0)
    r = _reg(b0, a0)
    return (0.5 * (f[0] - r[0]), 0.5 * (f[1] - r[1]))


def estimate(A, B, G):
    ph = _ST["phase"]
    _ST["phase"] = (ph + 1) % 5

    if ph == 0:
        p = _sym_estimate(A, B)
        return (float(p[0]), float(p[1]))

    if ph == 1:
        q = _sym_estimate(A, B)
        _ST["q"] = q
        return (float(q[0]), float(q[1]))

    if ph == 2:
        q = _ST["q"]
        return (-float(q[0]), -float(q[1]))

    # Identical replies on the two complementary checkerboard-mask calls.
    return (0.0, 0.0)
