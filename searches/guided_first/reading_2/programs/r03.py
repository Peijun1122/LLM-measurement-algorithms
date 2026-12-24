import numpy as np
from scipy import ndimage as nd


def _parabola(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _initial_shift(a, b):
    n = a.shape[0]
    c = (n - 1) * 0.5
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * 18.0 ** 2))
    sw = float(w.sum()) + 1e-12
    aa = a - float((a * w).sum() / sw)
    bb = b - float((b * w).sum() / sw)
    aw = aa * w
    bw = bb * w
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw)).real
    )
    R = 10
    mid = n // 2
    sub = corr[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(sub), sub.shape)
    jj = int(np.clip(j, 1, 2 * R - 1))
    ii = int(np.clip(i, 1, 2 * R - 1))
    u = (jj - R) + _parabola(sub[ii, jj - 1], sub[ii, jj], sub[ii, jj + 1])
    v = (ii - R) + _parabola(sub[ii - 1, jj], sub[ii, jj], sub[ii + 1, jj])
    return float(u), float(v)


def _forward_lk(a0, b0):
    n = a0.shape[0]
    c = (n - 1) * 0.5
    Y, X = np.mgrid[:n, :n].astype(float)
    dx = X - c
    dy = Y - c
    xs = dx / 10.0
    ys = dy / 10.0
    r2 = dx * dx + dy * dy

    u0, v0 = _initial_shift(a0, b0)
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], dtype=float)

    stages = (
        (1.6, 5, 8.0),
        (0.8, 5, 7.5),
        (0.0, 6, 7.0),
    )

    for sigma, iterations, sigma_w in stages:
        if sigma > 0.0:
            a = nd.gaussian_filter(a0, sigma, mode="nearest")
            b = nd.gaussian_filter(b0, sigma, mode="nearest")
        else:
            a = a0
            b = b0

        ay, ax = np.gradient(a)
        w0 = np.exp(-r2 / (2.0 * sigma_w * sigma_w))
        wsum0 = float(w0.sum()) + 1e-12

        for _ in range(iterations):
            U = p[0] + p[1] * xs + p[2] * ys
            V = p[3] + p[4] * xs + p[5] * ys
            xx = X + U
            yy = Y + V

            bw = nd.map_coordinates(b, [yy, xx], order=3, mode="nearest")
            res = bw - a

            inside = (
                (xx >= 0.0) & (xx <= n - 1.0) &
                (yy >= 0.0) & (yy <= n - 1.0)
            )

            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)

            sc = np.sqrt(float((w0 * res * res).sum()) / wsum0) + 1e-9
            w = w0 * inside / (1.0 + (res / (2.2 * sc)) ** 2)

            wf = w.ravel()
            rr = res.ravel()
            gxr = gx.ravel()
            gyr = gy.ravel()
            xr = xs.ravel()
            yr = ys.ravel()

            J = np.empty((n * n, 6), dtype=float)
            J[:, 0] = gxr
            J[:, 1] = gxr * xr
            J[:, 2] = gxr * yr
            J[:, 3] = gyr
            J[:, 4] = gyr * xr
            J[:, 5] = gyr * yr

            Jw = J * wf[:, None]
            H = J.T @ Jw
            g = Jw.T @ rr
            tr = float(np.trace(H))
            H += np.eye(6) * (1e-5 * tr + 1e-12)

            try:
                dp = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, g, rcond=None)[0]

            dp[0] = np.clip(dp[0], -1.5, 1.5)
            dp[3] = np.clip(dp[3], -1.5, 1.5)
            dp[1] = np.clip(dp[1], -0.6, 0.6)
            dp[2] = np.clip(dp[2], -0.6, 0.6)
            dp[4] = np.clip(dp[4], -0.6, 0.6)
            dp[5] = np.clip(dp[5], -0.6, 0.6)

            p += dp
            if sigma == 0.0 and abs(dp[0]) + abs(dp[3]) < 1e-3:
                break

    return float(p[0]), float(p[3])


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    n = 64
    k = (A.shape[0] - n) // 2
    sl = slice(k, k + n)

    fa = A[sl, sl] - G[sl, sl]
    fb = B[sl, sl] - G[sl, sl]
    fa = fa - np.median(fa)
    fb = fb - np.median(fb)

    uf, vf = _forward_lk(fa, fb)
    ub, vb = _forward_lk(fb, fa)

    return 0.5 * (uf - ub), 0.5 * (vf - vb)
