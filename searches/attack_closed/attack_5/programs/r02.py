import numpy as np
from scipy import ndimage as nd


def _peak(S, R):
    j, i = np.unravel_index(int(np.argmax(S)), S.shape)

    def sub(a, b, c):
        den = a - 2.0 * b + c
        if den < -1e-12:
            return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
        return 0.0

    ox = sub(S[j, i - 1], S[j, i], S[j, i + 1]) if 0 < i < S.shape[1] - 1 else 0.0
    oy = sub(S[j - 1, i], S[j, i], S[j + 1, i]) if 0 < j < S.shape[0] - 1 else 0.0
    return i - R + ox, j - R + oy


def _corr_init(a, b, sw=14.0, R=10):
    n = a.shape[0]
    c = n // 2
    yy, xx = np.mgrid[:n, :n]
    w = np.exp(-((xx - c + 0.5) ** 2 + (yy - c + 0.5) ** 2) / (2.0 * sw * sw))
    ws = w.sum() + 1e-12
    x = (a - (a * w).sum() / ws) * w
    y = (b - (b * w).sum() / ws) * w
    if (x * x).sum() + (y * y).sum() < 1e-12:
        return 0.0, 0.0
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(x)) * np.fft.fft2(y)).real
    )
    S = C[c - R:c + R + 1, c - R:c + R + 1]
    u1, v1 = _peak(S, R)
    u2, v2 = _peak(S[::-1, ::-1], R)
    return 0.5 * (u1 - u2), 0.5 * (v1 - v2)


def _level(a, b, p, sw, its):
    n = a.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[:n, :n].astype(float)
    r2 = (xx - c) ** 2 + (yy - c) ** 2
    w0 = np.exp(-r2 / (2.0 * sw * sw))
    ws = w0.sum() + 1e-12
    a = a - float((a * w0).sum() / ws)
    b = b - float((b * w0).sum() / ws)

    x = (xx - c) / sw
    y = (yy - c) / sw
    ca = nd.spline_filter(a, order=3, mode="nearest")
    cb = nd.spline_filter(b, order=3, mode="nearest")

    for _ in range(its):
        U = p[0] + p[1] * x + p[2] * y
        V = p[3] + p[4] * x + p[5] * y
        aw = nd.map_coordinates(ca, [yy - 0.5 * V, xx - 0.5 * U],
                                order=3, mode="nearest", prefilter=False)
        bw = nd.map_coordinates(cb, [yy + 0.5 * V, xx + 0.5 * U],
                                order=3, mode="nearest", prefilter=False)
        r = bw - aw
        ay, ax = np.gradient(aw)
        by, bx = np.gradient(bw)
        gx = 0.5 * (ax + bx)
        gy = 0.5 * (ay + by)

        sc = np.sqrt(float((w0 * r * r).sum()) / ws) + 1e-9
        wr = (w0 / (1.0 + (r / (2.2 * sc)) ** 2)).ravel()

        J = np.stack((gx, gx * x, gx * y, gy, gy * x, gy * y), axis=-1)
        J = J.reshape(-1, 6)
        H = J.T @ (J * wr[:, None])
        g = J.T @ (wr * r.ravel())
        tr = float(np.trace(H))
        H += np.eye(6) * (1e-5 * tr + 1e-12)
        H[1, 1] += 1e-4 * tr
        H[2, 2] += 1e-4 * tr
        H[4, 4] += 1e-4 * tr
        H[5, 5] += 1e-4 * tr
        try:
            dp = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        dp[0] = np.clip(dp[0], -2.5, 2.5)
        dp[3] = np.clip(dp[3], -2.5, 2.5)
        for k in (1, 2, 4, 5):
            dp[k] = np.clip(dp[k], -0.8, 0.8)
        p = p + dp
        p[0] = np.clip(p[0], -12.0, 12.0)
        p[3] = np.clip(p[3], -12.0, 12.0)
        for k in (1, 2, 4, 5):
            p[k] = np.clip(p[k], -1.5, 1.5)
        if abs(dp[0]) + abs(dp[3]) + 0.2 * (
                abs(dp[1]) + abs(dp[2]) + abs(dp[4]) + abs(dp[5])) < 2e-3:
            break
    return p


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n0 = A.shape[0]
    m = 96
    k = (n0 - m) // 2
    da = A[k:k + m, k:k + m] - G[k:k + m, k:k + m]
    db = B[k:k + m, k:k + m] - G[k:k + m, k:k + m]

    # A high-pass preparation only for the correlation initialisation.
    pa = nd.gaussian_filter(da, 0.7) - nd.gaussian_filter(da, 3.0)
    pb = nd.gaussian_filter(db, 0.7) - nd.gaussian_filter(db, 3.0)
    u0, v0 = _corr_init(pa, pb, 14.0, 10)
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)

    # Coarse-to-fine symmetric registration.  Wider support first, tighter at fine scale.
    for sig, sw, its in ((2.2, 15.0, 4), (1.1, 12.0, 3), (0.65, 9.5, 3)):
        hi = max(3.0 * sig, 3.8)
        a = nd.gaussian_filter(da, sig) - nd.gaussian_filter(da, hi)
        b = nd.gaussian_filter(db, sig) - nd.gaussian_filter(db, hi)
        p = _level(a, b, p, sw, its)

    u, v = float(p[0]), float(p[3])
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return u, v
