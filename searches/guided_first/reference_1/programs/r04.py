import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init_shift(a, b):
    n = a.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[:n, :n].astype(float)
    win = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 20.0 * 20.0))
    aa = a * win
    bb = b * win
    aa -= aa.mean()
    bb -= bb.mean()
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(aa)) *
                                      np.fft.fft2(bb)).real)
    c0 = n // 2
    R = 12
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    u = i - R + _p3(S[j, i - 1], S[j, i], S[j, i + 1])
    v = j - R + _p3(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(u), float(v)


def _flow_level(a, b, p, x, y, xn, yn, sw, iters, order):
    n = a.shape[0]
    Yl, Xl = np.mgrid[:n, :n].astype(float)
    w0 = np.exp(-(x * x + y * y) / (2.0 * sw * sw))
    wsum = float(w0.sum()) + 1e-12

    p = p.copy()
    xr = xn.ravel()
    yr = yn.ravel()

    for _ in range(iters):
        U = p[0] + p[1] * xn + p[2] * yn
        V = p[3] + p[4] * xn + p[5] * yn

        aw = nd.map_coordinates(a, [Yl - 0.5 * V, Xl - 0.5 * U],
                                order=order, mode='nearest')
        bw = nd.map_coordinates(b, [Yl + 0.5 * V, Xl + 0.5 * U],
                                order=order, mode='nearest')

        r = bw - aw - p[6]
        sc = np.sqrt(float((w0 * r * r).sum()) / wsum) + 1e-6
        w = w0 / (1.0 + (r / (2.2 * sc)) ** 2)

        gya, gxa = np.gradient(aw)
        gyb, gxb = np.gradient(bw)
        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)

        gxr = gx.ravel()
        gyr = gy.ravel()
        wr = w.ravel()
        rr = r.ravel()

        J = np.empty((gxr.size, 7), dtype=float)
        J[:, 0] = gxr
        J[:, 1] = gxr * xr
        J[:, 2] = gxr * yr
        J[:, 3] = gyr
        J[:, 4] = gyr * xr
        J[:, 5] = gyr * yr
        J[:, 6] = -1.0

        H = J.T @ (J * wr[:, None])
        g = J.T @ (wr * rr)

        tr = float(np.trace(H)) / 7.0 + 1e-12
        H += np.diag([1e-8, 1e-4, 1e-4, 1e-8, 1e-4, 1e-4, 1e-6]) * tr
        H += np.eye(7) * (1e-12 * tr + 1e-15)

        try:
            dp = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break

        dp[0] = np.clip(dp[0], -1.0, 1.0)
        dp[3] = np.clip(dp[3], -1.0, 1.0)
        dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -1.0, 1.0)
        dp[6] = np.clip(dp[6], -2.0, 2.0)

        p += dp
        p[0] = np.clip(p[0], -12.0, 12.0)
        p[3] = np.clip(p[3], -12.0, 12.0)
        p[[1, 2, 4, 5]] = np.clip(p[[1, 2, 4, 5]], -12.0, 12.0)
        p[6] = np.clip(p[6], -10.0, 10.0)

        if (abs(dp[0]) + abs(dp[3]) < 1.5e-3 and
                np.max(np.abs(dp[[1, 2, 4, 5]])) < 3e-3):
            break

    return p


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    # Remove the static camera-side scene first.
    a = A - G
    b = B - G
    med = 0.5 * (float(np.median(a)) + float(np.median(b)))
    a -= med
    b -= med

    q = np.concatenate([a.ravel(), b.ravel()])
    sc = 1.4826 * float(np.median(np.abs(q - np.median(q)))) + 1e-9
    a /= sc
    b /= sc

    # Coarse center-weighted correlation for initialization.
    a0 = nd.gaussian_filter(a, 1.0, mode='nearest')
    b0 = nd.gaussian_filter(b, 1.0, mode='nearest')
    u0, v0 = _init_shift(a0, b0)

    # Central 64 x 64 crop; Gaussian weighting makes edges negligible.
    k = (a.shape[0] - 64) // 2
    ac = a[k:k + 64, k:k + 64]
    bc = b[k:k + 64, k:k + 64]

    Y, X = np.mgrid[:64, :64].astype(float)
    x = X + k - 63.5
    y = Y + k - 63.5
    xn = x / 16.0
    yn = y / 16.0

    # p = [u0, u_x, u_y, v0, v_x, v_y, residual offset]
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0, 0.0], dtype=float)

    for sg, sw, iters, order in ((1.4, 9.5, 7, 1),
                                 (0.7, 8.5, 5, 1),
                                 (0.4, 7.5, 5, 3)):
        aa = nd.gaussian_filter(ac, sg, mode='nearest')
        bb = nd.gaussian_filter(bc, sg, mode='nearest')
        p = _flow_level(aa, bb, p, x, y, xn, yn, sw, iters, order)

    # For an affine field the value at the symmetric centre equals the
    # mean over the central 10 x 10 pixels (whose centroid is 63.5, 63.5).
    return float(p[0]), float(p[3])
