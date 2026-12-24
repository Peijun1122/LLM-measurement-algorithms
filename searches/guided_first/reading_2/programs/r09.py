import numpy as np
from scipy import ndimage as nd

_N = 72
_SCALE = 12.0
_Q10 = 8.25 / (_SCALE * _SCALE)


def _parabola(l, m, r):
    d = l - 2.0 * m + r
    if not np.isfinite(d) or d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _foreground(F, G):
    d = np.asarray(F, dtype=float) - np.asarray(G, dtype=float)
    med = float(np.median(d))
    d = d - med
    mad = 1.4826 * float(np.median(np.abs(d))) + 1e-9
    z = d / mad
    # Suppress hot pixels and very bright outliers without destroying particle edges.
    return np.clip(z, -8.0, 8.0)


def _init_shift(a, b):
    n = a.shape[0]
    mid = n // 2
    c = (n - 1) * 0.5
    Y, X = np.mgrid[:n, :n].astype(float)
    s = 11.0
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * s * s))

    # Light smoothing improves the correlation in dim, noisy recordings.
    sa = nd.gaussian_filter(a, 0.9, mode='nearest')
    sb = nd.gaussian_filter(b, 0.9, mode='nearest')
    aw = (sa - float(sa.mean())) * w
    bw = sb - float(sb.mean())

    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw)).real
    )
    R = 10
    sub = corr[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(sub), sub.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    u = (i - R) + _parabola(sub[j, i - 1], sub[j, i], sub[j, i + 1])
    v = (j - R) + _parabola(sub[j - 1, i], sub[j, i], sub[j + 1, i])
    return float(u), float(v)


def _lk_quad(a0, b0):
    n = a0.shape[0]
    c = (n - 1) * 0.5
    Y, X = np.mgrid[:n, :n].astype(float)
    dx = X - c
    dy = Y - c
    Xf = X.ravel()
    Yf = Y.ravel()
    xs = (dx / _SCALE).ravel()
    ys = (dy / _SCALE).ravel()
    N = n * n

    Bmat = np.column_stack((
        np.ones(N), xs, ys, xs * xs, xs * ys, ys * ys
    ))

    u0, v0 = _init_shift(a0, b0)
    p = np.zeros(12, dtype=float)
    p[0] = u0
    p[6] = v0

    stages = ((0.9, 5, 10.5), (0.0, 6, 11.5))
    reg_diag = np.array([1, 1, 1, 3, 3, 3, 1, 1, 1, 3, 3, 3], dtype=float)
    r2 = ((X - c) ** 2 + (Y - c) ** 2).ravel()

    for sigma, iterations, sigma_w in stages:
        if sigma > 0.0:
            a = nd.gaussian_filter(a0, sigma, mode='nearest')
            b = nd.gaussian_filter(b0, sigma, mode='nearest')
        else:
            a = a0
            b = b0

        bspline = nd.spline_filter(b, order=3, mode='nearest')
        ay, ax = np.gradient(a)
        axf = ax.ravel()
        ayf = ay.ravel()
        af = a.ravel()
        w0 = np.exp(-r2 / (2.0 * sigma_w * sigma_w)) * (np.abs(a0.ravel()) > 0.0)

        # Avoid depending on very dark/noisy regions while retaining all particles.
        for _ in range(iterations):
            u = Bmat @ p[:6]
            v = Bmat @ p[6:]
            xx = Xf + u
            yy = Yf + v
            inside = (
                (xx >= 0.0) & (xx <= n - 1.0) &
                (yy >= 0.0) & (yy <= n - 1.0)
            )

            bw = nd.map_coordinates(
                bspline, [yy, xx], order=3, prefilter=False, mode='nearest'
            )
            res = bw - af

            bw2 = bw.reshape(n, n)
            by, bx = np.gradient(bw2)
            gx = 0.5 * (axf + bx.ravel())
            gy = 0.5 * (ayf + by.ravel())

            active = w0 * inside
            denom = float(active.sum()) + 1e-12
            sc = np.sqrt(float((active * res * res).sum()) / denom) + 1e-9
            w = active / (1.0 + (res / (2.0 * sc)) ** 2)

            J = np.empty((N, 12), dtype=float)
            J[:, :6] = gx[:, None] * Bmat
            J[:, 6:] = gy[:, None] * Bmat
            Jw = J * w[:, None]

            H = J.T @ Jw
            g = Jw.T @ res
            tr = float(np.trace(H)) + 1e-12
            H += np.diag(1e-4 * tr * reg_diag)
            H += np.eye(12) * 1e-8

            try:
                dp = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, g, rcond=None)[0]

            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[6] = np.clip(dp[6], -1.0, 1.0)
            for k in (1, 2, 7, 8):
                dp[k] = np.clip(dp[k], -0.4, 0.4)
            for k in (3, 4, 5, 9, 10, 11):
                dp[k] = np.clip(dp[k], -0.2, 0.2)

            p += dp
            p[0] = np.clip(p[0], -11.0, 11.0)
            p[6] = np.clip(p[6], -11.0, 11.0)

            if float(np.linalg.norm(dp)) < 0.01:
                break

    u_mean = p[0] + _Q10 * (p[3] + p[5])
    v_mean = p[6] + _Q10 * (p[9] + p[11])
    return float(u_mean), float(v_mean)


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    k = (A.shape[0] - _N) // 2
    sl = slice(k, k + _N)

    za = _foreground(A[sl, sl], G[sl, sl])
    zb = _foreground(B[sl, sl], G[sl, sl])

    uf, vf = _lk_quad(za, zb)
    ub, vb = _lk_quad(zb, za)

    u = 0.5 * (uf - ub)
    v = 0.5 * (vf - vb)
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))
