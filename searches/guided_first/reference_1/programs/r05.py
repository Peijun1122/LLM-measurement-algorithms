import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init_shift(a, b, R=11):
    n = a.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[:n, :n].astype(float)
    win = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 13.0 * 13.0))
    aa = a * win
    bb = b * win
    aa -= aa.mean()
    bb -= bb.mean()
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(aa)) *
                                      np.fft.fft2(bb)).real)
    c0 = n // 2
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    u = i - R + _p3(S[j, i - 1], S[j, i], S[j, i + 1])
    v = j - R + _p3(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(u), float(v)


def _fit_level(a, b, p, x, y, xn, yn, sw, iters, order):
    n = a.shape[0]
    Yl, Xl = np.mgrid[:n, :n].astype(float)
    B0 = np.ones_like(xn)
    B1 = xn
    B2 = yn
    B3 = xn * xn
    B4 = xn * yn
    B5 = yn * yn
    Bf = np.stack([B0, B1, B2, B3, B4, B5], axis=-1).reshape(-1, 6)

    w0 = np.exp(-(x * x + y * y) / (2.0 * sw * sw))
    wsum = float(w0.sum()) + 1e-12
    p = p.copy()

    for _ in range(iters):
        u = (p[0] * B0 + p[1] * B1 + p[2] * B2 +
             p[3] * B3 + p[4] * B4 + p[5] * B5)
        v = (p[6] * B0 + p[7] * B1 + p[8] * B2 +
             p[9] * B3 + p[10] * B4 + p[11] * B5)

        bw = nd.map_coordinates(b, [Yl + v, Xl + u],
                                order=order, mode='nearest')
        r = bw - a
        sc = np.sqrt(float((w0 * r * r).sum()) / wsum) + 1e-5
        w = w0 / (1.0 + (r / (2.6 * sc)) ** 2)

        gya, gxa = np.gradient(a)
        gyb, gxb = np.gradient(bw)
        gx = (0.5 * (gxa + gxb)).ravel()
        gy = (0.5 * (gya + gyb)).ravel()

        J = np.empty((gx.size, 12), dtype=float)
        J[:, :6] = gx[:, None] * Bf
        J[:, 6:] = gy[:, None] * Bf

        wr = w.ravel()
        rr = r.ravel()
        H = J.T @ (J * wr[:, None])
        g = J.T @ (wr * rr)

        tr = float(np.trace(H)) / 12.0 + 1e-12
        d = np.array([1e-7, 2e-4, 2e-4, 1.5e-3, 4e-3, 1.5e-3])
        d = np.concatenate([d, d]) * tr
        H += np.diag(d) + np.eye(12) * (1e-11 * tr + 1e-15)

        try:
            dp = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break

        dp[0] = np.clip(dp[0], -0.8, 0.8)
        dp[6] = np.clip(dp[6], -0.8, 0.8)
        dp[[1, 2, 7, 8]] = np.clip(dp[[1, 2, 7, 8]], -0.5, 0.5)
        dp[[3, 4, 5, 9, 10, 11]] = np.clip(
            dp[[3, 4, 5, 9, 10, 11]], -0.7, 0.7)

        p += dp
        p[0] = np.clip(p[0], -11.5, 11.5)
        p[6] = np.clip(p[6], -11.5, 11.5)
        p[[1, 2, 7, 8]] = np.clip(p[[1, 2, 7, 8]], -18.0, 18.0)
        p[[3, 4, 5, 9, 10, 11]] = np.clip(
            p[[3, 4, 5, 9, 10, 11]], -30.0, 30.0)

        if (abs(dp[0]) + abs(dp[6]) < 1.5e-3 and
                np.max(np.abs(dp[[1, 2, 7, 8]])) < 3e-3):
            break

    return p


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    a = A - G
    b = B - G
    med = 0.5 * (float(np.median(a)) + float(np.median(b)))
    a -= med
    b -= med

    q = np.concatenate([a.ravel(), b.ravel()])
    sc = 1.4826 * float(np.median(np.abs(q - np.median(q)))) + 1e-9
    a /= sc
    b /= sc

    # Centre-weighted coarse registration on the central 64 x 64 crop.
    k = (a.shape[0] - 64) // 2
    ac = a[k:k + 64, k:k + 64]
    bc = b[k:k + 64, k:k + 64]
    a0 = nd.gaussian_filter(ac, 1.0, mode='nearest')
    b0 = nd.gaussian_filter(bc, 1.0, mode='nearest')
    u0, v0 = _init_shift(a0, b0)

    Y, X = np.mgrid[:64, :64].astype(float)
    x = X + k - 63.5
    y = Y + k - 63.5
    S = 12.0
    xn = x / S
    yn = y / S

    # p = [u0, ux, uy, uxx, uxy, uyy, v0, vx, vy, vxx, vxy, vyy]
    p = np.zeros(12, dtype=float)
    p[0] = u0
    p[6] = v0

    for sg, sw, iters, order in ((1.5, 10.0, 7, 1),
                                 (0.75, 9.0, 6, 1),
                                 (0.0, 8.0, 6, 3)):
        aa = nd.gaussian_filter(ac, sg, mode='nearest') if sg else ac
        bb = nd.gaussian_filter(bc, sg, mode='nearest') if sg else bc
        p = _fit_level(aa, bb, p, x, y, xn, yn, sw, iters, order)

    # Mean over the central 10x10 has E[x^2] = E[y^2] = 8.25.
    f = 8.25 / (S * S)
    uc = float(p[0] + f * (p[3] + p[5]))
    vc = float(p[6] + f * (p[9] + p[11]))
    return uc, vc
