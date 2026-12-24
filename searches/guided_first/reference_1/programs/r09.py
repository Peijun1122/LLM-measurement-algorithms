import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init_shift(a, b, sigma=13.0, R=11):
    n = a.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[:n, :n].astype(float)
    win = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * sigma * sigma))
    aa = (a - a.mean()) * win
    bb = (b - b.mean()) * win
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    c0 = n // 2
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    u = (i - R) + _p3(S[j, i - 1], S[j, i], S[j, i + 1])
    v = (j - R) + _p3(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(u), float(v)


def _basis(xn, yn):
    return (np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn)


def _fit_quadratic(a, b, p, xn, yn, sw, iters, order):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    B0, B1, B2, B3, B4, B5 = _basis(xn, yn)
    Bf = np.stack([B0, B1, B2, B3, B4, B5], axis=-1).reshape(-1, 6)
    w0 = np.exp(-((X - (n - 1) / 2.0) ** 2 +
                  (Y - (n - 1) / 2.0) ** 2) / (2.0 * sw * sw))
    wsum = float(w0.sum()) + 1e-12
    p = p.copy()

    for _ in range(iters):
        u = p[0] * B0 + p[1] * B1 + p[2] * B2 + p[3] * B3 + p[4] * B4 + p[5] * B5
        v = p[6] * B0 + p[7] * B1 + p[8] * B2 + p[9] * B3 + p[10] * B4 + p[11] * B5

        bw = nd.map_coordinates(b, [Y + v, X + u], order=order, mode='nearest')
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
            dp[[3, 4, 5, 9, 10, 11]], -0.7, 0.7
        )

        p += dp
        p[0] = np.clip(p[0], -11.5, 11.5)
        p[6] = np.clip(p[6], -11.5, 11.5)
        p[[1, 2, 7, 8]] = np.clip(p[[1, 2, 7, 8]], -18.0, 18.0)
        p[[3, 4, 5, 9, 10, 11]] = np.clip(
            p[[3, 4, 5, 9, 10, 11]], -30.0, 30.0
        )

        if (abs(dp[0]) + abs(dp[6]) < 1.5e-3 and
                np.max(np.abs(dp[[1, 2, 7, 8]])) < 3e-3):
            break
    return p


def _quadratic_field(p, xn, yn):
    B0, B1, B2, B3, B4, B5 = _basis(xn, yn)
    U = p[0] * B0 + p[1] * B1 + p[2] * B2 + p[3] * B3 + p[4] * B4 + p[5] * B5
    V = p[6] * B0 + p[7] * B1 + p[8] * B2 + p[9] * B3 + p[10] * B4 + p[11] * B5
    return U, V


def _residual_level(a, b, U0, V0, du, dv, sg, sigma_s, iters, order):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)

    if sg > 0:
        aa = nd.gaussian_filter(a, sg, mode='nearest')
        bb = nd.gaussian_filter(b, sg, mode='nearest')
    else:
        aa, bb = a, b

    gya, gxa = np.gradient(aa)
    gyb0, gxb0 = np.gradient(bb)

    for _ in range(iters):
        yy = Y + V0 + dv
        xx = X + U0 + du

        bw = nd.map_coordinates(bb, [yy, xx], order=order, mode='nearest')
        gyb = nd.map_coordinates(gyb0, [yy, xx], order=1, mode='nearest')
        gxb = nd.map_coordinates(gxb0, [yy, xx], order=1, mode='nearest')

        r = bw - aa
        med = float(np.median(r))
        rr = r - med
        sc = 1.4826 * float(np.median(np.abs(rr))) + 1e-4
        rw = 1.0 / (1.0 + (rr / (2.3 * sc)) ** 2)

        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)

        A11 = nd.gaussian_filter(rw * gx * gx, sigma_s, mode='nearest')
        A22 = nd.gaussian_filter(rw * gy * gy, sigma_s, mode='nearest')
        A12 = nd.gaussian_filter(rw * gx * gy, sigma_s, mode='nearest')
        bx = nd.gaussian_filter(rw * gx * rr, sigma_s, mode='nearest')
        by = nd.gaussian_filter(rw * gy * rr, sigma_s, mode='nearest')

        scale = float(np.median(A11 + A22)) + 1e-7
        reg = 0.025 * scale + 1e-6
        A11 = A11 + reg
        A22 = A22 + reg
        det = A11 * A22 - A12 * A12 + 1e-12

        su = -(A22 * bx - A12 * by) / det
        sv = -(-A12 * bx + A11 * by) / det

        su = np.clip(su, -0.65, 0.65)
        sv = np.clip(sv, -0.65, 0.65)
        su = nd.gaussian_filter(su, 0.75, mode='nearest')
        sv = nd.gaussian_filter(sv, 0.75, mode='nearest')

        du += su
        dv += sv

        du = 0.90 * du + 0.10 * nd.gaussian_filter(du, 1.1, mode='nearest')
        dv = 0.90 * dv + 0.10 * nd.gaussian_filter(dv, 1.1, mode='nearest')

        du = np.clip(du, -7.0, 7.0)
        dv = np.clip(dv, -7.0, 7.0)

        if max(float(np.max(np.abs(su))),
               float(np.max(np.abs(sv)))) < 2e-3:
            break
    return du, dv


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    af = A - G
    bf = B - G
    med = 0.5 * (float(np.median(af)) + float(np.median(bf)))
    af -= med
    bf -= med

    q = np.concatenate([af.ravel(), bf.ravel()])
    sc0 = 1.4826 * float(np.median(np.abs(q - np.median(q)))) + 1e-9
    af /= sc0
    bf /= sc0

    n = 64
    k = (af.shape[0] - n) // 2
    a = af[k:k + n, k:k + n]
    b = bf[k:k + n, k:k + n]

    a0 = nd.gaussian_filter(a, 1.0, mode='nearest')
    b0 = nd.gaussian_filter(b, 1.0, mode='nearest')
    u0, v0 = _init_shift(a0, b0, sigma=13.0, R=11)

    Y, X = np.mgrid[:n, :n].astype(float)
    x = X + k - 63.5
    y = Y + k - 63.5
    S = 12.0
    xn = x / S
    yn = y / S

    p = np.zeros(12, dtype=float)
    p[0] = u0
    p[6] = v0

    for sg, sw, iters, order in ((1.5, 10.0, 7, 1),
                                 (0.75, 9.0, 6, 1),
                                 (0.0, 8.0, 6, 3)):
        aa = nd.gaussian_filter(a, sg, mode='nearest') if sg > 0 else a
        bb = nd.gaussian_filter(b, sg, mode='nearest') if sg > 0 else b
        p = _fit_quadratic(aa, bb, p, xn, yn, sw, iters, order)

    U0, V0 = _quadratic_field(p, xn, yn)
    U0 = np.clip(U0, -11.5, 11.5)
    V0 = np.clip(V0, -11.5, 11.5)

    du = np.zeros_like(U0)
    dv = np.zeros_like(V0)

    du, dv = _residual_level(a, b, U0, V0, du, dv,
                             sg=1.0, sigma_s=4.2, iters=5, order=1)
    du, dv = _residual_level(a, b, U0, V0, du, dv,
                             sg=0.0, sigma_s=3.1, iters=6, order=3)

    U = np.clip(U0 + du, -11.5, 11.5)
    V = np.clip(V0 + dv, -11.5, 11.5)

    lo = 59 - k
    hi = 69 - k
    u_c = float(U[lo:hi, lo:hi].mean())
    v_c = float(V[lo:hi, lo:hi].mean())
    return u_c, v_c
