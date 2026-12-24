import numpy as np
from scipy import ndimage as nd


def _parabola(l, m, r):
    d = l - 2.0 * m + r
    if not np.isfinite(d) or d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init_shift(a, b):
    n = a.shape[0]
    c = (n - 1) * 0.5
    Y, X = np.mgrid[:n, :n].astype(float)
    s = 8.0
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * s * s))
    aw = (a - float(a.mean())) * w
    bw = b - float(b.mean())
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw)).real
    )
    R = 8
    mid = n // 2
    sub = corr[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(sub), sub.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    u = (i - R) + _parabola(sub[j, i - 1], sub[j, i], sub[j, i + 1])
    v = (j - R) + _parabola(sub[j - 1, i], sub[j, i], sub[j + 1, i])
    return float(u), float(v)


def _lk(a0, b0):
    n = a0.shape[0]
    c = (n - 1) * 0.5
    Y, X = np.mgrid[:n, :n].astype(float)
    dx = X - c
    dy = Y - c
    xs = dx / 10.0
    ys = dy / 10.0
    r2 = dx * dx + dy * dy

    u0, v0 = _init_shift(a0, b0)
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], dtype=float)

    stages = ((1.5, 6, 6.0), (0.8, 6, 7.0), (0.0, 6, 7.0))

    for sigma, iterations, sigma_w in stages:
        if sigma > 0.0:
            a = nd.gaussian_filter(a0, sigma, mode='nearest')
            b = nd.gaussian_filter(b0, sigma, mode='nearest')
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

            bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
            res = bw - a
            inside = (
                (xx >= 0.0) & (xx <= n - 1.0) &
                (yy >= 0.0) & (yy <= n - 1.0)
            )

            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)

            sc = np.sqrt(float((w0 * res * res).sum()) / wsum0) + 1e-9
            w = w0 * inside / (1.0 + (res / (2.0 * sc)) ** 2)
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
            H += np.eye(6) * (1e-4 * float(np.trace(H)) + 1e-12)

            try:
                dp = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, g, rcond=None)[0]

            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[3] = np.clip(dp[3], -1.0, 1.0)
            dp[1] = np.clip(dp[1], -0.5, 0.5)
            dp[2] = np.clip(dp[2], -0.5, 0.5)
            dp[4] = np.clip(dp[4], -0.5, 0.5)
            dp[5] = np.clip(dp[5], -0.5, 0.5)

            p += dp
            if abs(dp[0]) + abs(dp[3]) < 1e-3:
                break

    return float(p[0]), float(p[3])


def _score_candidate(hi_a, hi_b, u, v):
    n = hi_a.shape[0]
    c = (n - 1) * 0.5
    Y, X = np.mgrid[:n, :n].astype(float)
    xx = X + u
    yy = Y + v
    inside = (
        (xx >= 0.0) & (xx <= n - 1.0) &
        (yy >= 0.0) & (yy <= n - 1.0)
    )
    hb = nd.map_coordinates(hi_b, [yy, xx], order=1, mode='constant', cval=0.0)
    mx = X + 0.5 * u - c
    my = Y + 0.5 * v - c
    w = np.exp(-(mx * mx + my * my) / (2.0 * 10.0 * 10.0)) * inside

    sa = float((w * hi_a * hi_a).sum())
    sb = float((w * hb * hb).sum())
    num = float((w * hi_a * hb).sum())
    return num / (np.sqrt(sa * sb) + 1e-12)


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    n = 48
    k = (A.shape[0] - n) // 2
    sl = slice(k, k + n)
    a = A[sl, sl]
    b = B[sl, sl]
    g = G[sl, sl]

    uf, vf = _lk(a, b)
    ub, vb = _lk(b, a)

    fg_a = a - g
    fg_b = b - g
    hi_a = (nd.gaussian_filter(fg_a, 0.7, mode='nearest') -
            nd.gaussian_filter(fg_a, 2.5, mode='nearest'))
    hi_b = (nd.gaussian_filter(fg_b, 0.7, mode='nearest') -
            nd.gaussian_filter(fg_b, 2.5, mode='nearest'))

    sf = _score_candidate(hi_a, hi_b, uf, vf)
    sb = _score_candidate(hi_a, hi_b, -ub, -vb)

    tau = 0.05
    m = max(sf, sb)
    wf = np.exp((sf - m) / tau)
    wb = np.exp((sb - m) / tau)
    sw = wf + wb + 1e-15

    u = (wf * uf + wb * (-ub)) / sw
    v = (wf * vf + wb * (-vb)) / sw
    return float(u), float(v)
