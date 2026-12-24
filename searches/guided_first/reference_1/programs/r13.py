import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init_shift(a, b, sigma=14.0, R=11):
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


def _down2(f):
    f = nd.gaussian_filter(f, 0.8, mode='nearest')
    return f[::2, ::2]


def _upsample(f, shape):
    sy = shape[0] / float(f.shape[0])
    sx = shape[1] / float(f.shape[1])
    out = nd.zoom(f, (sy, sx), order=1, mode='nearest', prefilter=False)
    if out.shape != shape:
        z = np.zeros(shape, dtype=float)
        h = min(shape[0], out.shape[0])
        w = min(shape[1], out.shape[1])
        z[:h, :w] = out[:h, :w]
        out = z
    return out


def _dense_level(a, b, u, v, sigma_s, iters, order):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    u = u.copy()
    v = v.copy()

    gya, gxa = np.gradient(a)
    if order == 3:
        bcoef = nd.spline_filter(b, order=3, mode='nearest')

    for _ in range(iters):
        if order == 3:
            bw = nd.map_coordinates(
                bcoef, [Y + v, X + u], order=3,
                mode='nearest', prefilter=False
            )
        else:
            bw = nd.map_coordinates(
                b, [Y + v, X + u], order=1, mode='nearest'
            )
        r = bw - a
        med = float(np.median(r))
        rr = r - med
        sc = 1.4826 * float(np.median(np.abs(rr))) + 1e-4
        rw = 1.0 / (1.0 + (rr / (2.2 * sc)) ** 2)

        gyb, gxb = np.gradient(bw)
        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)

        wgx2 = nd.gaussian_filter(rw * gx * gx, sigma_s, mode='nearest')
        wgy2 = nd.gaussian_filter(rw * gy * gy, sigma_s, mode='nearest')
        wgxy = nd.gaussian_filter(rw * gx * gy, sigma_s, mode='nearest')
        bx = nd.gaussian_filter(rw * gx * rr, sigma_s, mode='nearest')
        by = nd.gaussian_filter(rw * gy * rr, sigma_s, mode='nearest')

        reg = 1e-3 * (float(np.median(wgx2 + wgy2)) + 1e-6)
        lam = 0.035
        A11 = wgx2 + reg + lam * (float(np.median(wgx2)) + 1e-5)
        A22 = wgy2 + reg + lam * (float(np.median(wgy2)) + 1e-5)
        A12 = wgxy
        det = A11 * A22 - A12 * A12 + 1e-12

        du = -(A22 * bx - A12 * by) / det
        dv = -(-A12 * bx + A11 * by) / det

        lim = 1.0 if n > 64 else 0.75
        du = np.clip(du, -lim, lim)
        dv = np.clip(dv, -lim, lim)
        du = nd.gaussian_filter(du, 0.9, mode='nearest')
        dv = nd.gaussian_filter(dv, 0.9, mode='nearest')

        u += du
        v += dv

        u = 0.85 * u + 0.15 * nd.gaussian_filter(u, 1.2, mode='nearest')
        v = 0.85 * v + 0.15 * nd.gaussian_filter(v, 1.2, mode='nearest')

        u = np.clip(u, -11.0, 11.0)
        v = np.clip(v, -11.0, 11.0)

        if max(float(np.max(np.abs(du))),
               float(np.max(np.abs(dv)))) < 1e-3:
            break

    return u, v


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    a_all = A - G
    b_all = B - G
    med = 0.5 * (float(np.median(a_all)) + float(np.median(b_all)))
    a_all -= med
    b_all -= med

    q = np.concatenate([a_all.ravel(), b_all.ravel()])
    sc = 1.4826 * float(np.median(np.abs(q - np.median(q)))) + 1e-9
    a_all /= sc
    b_all /= sc

    n = 64
    k = (a_all.shape[0] - n) // 2
    a = a_all[k:k + n, k:k + n].copy()
    b = b_all[k:k + n, k:k + n].copy()

    a0 = nd.gaussian_filter(a, 0.9, mode='nearest')
    b0 = nd.gaussian_filter(b, 0.9, mode='nearest')
    u0, v0 = _init_shift(a0, b0, sigma=14.0, R=11)

    a1 = _down2(a)
    b1 = _down2(b)
    a2 = _down2(a1)
    b2 = _down2(b1)

    u = np.full(a2.shape, u0 / 4.0, dtype=float)
    v = np.full(a2.shape, v0 / 4.0, dtype=float)

    levels = [
        (a2, b2, 2.4, 6, 1),
        (a1, b1, 2.6, 5, 1),
        (a,  b,  3.2, 6, 3),
    ]
    for idx, (aa, bb, sig, its, order) in enumerate(levels):
        if idx > 0:
            u = _upsample(u, aa.shape) * 2.0
            v = _upsample(v, aa.shape) * 2.0
        u, v = _dense_level(aa, bb, u, v, sig, its, order)

    # Warp B by the locally adaptive baseline and solve for its residual.
    Y, X = np.mgrid[:n, :n].astype(float)
    bcoef = nd.spline_filter(b, order=3, mode='nearest')
    bw = nd.map_coordinates(
        bcoef, [Y + v, X + u], order=3,
        mode='nearest', prefilter=False
    )
    r = bw - a
    medr = float(np.median(r))
    rr = r - medr
    scr = 1.4826 * float(np.median(np.abs(rr))) + 1e-4
    rw = 1.0 / (1.0 + (rr / (2.5 * scr)) ** 2)

    gya, gxa = np.gradient(a)
    gyb, gxb = np.gradient(bw)
    gx = 0.5 * (gxa + gxb)
    gy = 0.5 * (gya + gyb)

    # 3x3 Gauss nodes matching the second moment 8.25 of the central 10x10.
    center = 31.5
    off = np.sqrt(8.25 * 3.0) * 0.7745966692414834
    nodes = np.array([center - off, center, center + off])
    w1 = np.array([5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0])
    w2 = w1[:, None] * w1[None, :]

    sig_q = 7.0
    ext = 18
    U_nodes = np.zeros((3, 3), dtype=float)
    V_nodes = np.zeros((3, 3), dtype=float)

    ridge_base = np.array(
        [1e-5, 3e-4, 3e-4, 1.5e-3, 3e-3, 1.5e-3], dtype=float
    )
    ridge = np.concatenate([ridge_base, ridge_base])

    for jy in range(3):
        yc = nodes[jy]
        y0 = max(0, int(np.floor(yc - ext)))
        y1 = min(n, int(np.ceil(yc + ext)) + 1)
        for ix in range(3):
            xc = nodes[ix]
            x0 = max(0, int(np.floor(xc - ext)))
            x1 = min(n, int(np.ceil(xc + ext)) + 1)

            Yp, Xp = np.mgrid[y0:y1, x0:x1].astype(float)
            dx = Xp - xc
            dy = Yp - yc
            gw = np.exp(-(dx * dx + dy * dy) / (2.0 * sig_q * sig_q))

            gxp = gx[y0:y1, x0:x1]
            gyp = gy[y0:y1, x0:x1]
            rrp = rr[y0:y1, x0:x1]
            w = (gw * rw[y0:y1, x0:x1]).ravel()

            xn = (dx / sig_q).ravel()
            yn = (dy / sig_q).ravel()
            Bf = np.stack(
                [np.ones_like(xn), xn, yn,
                 xn * xn, xn * yn, yn * yn], axis=1
            )
            N = xn.size
            J = np.empty((N, 12), dtype=float)
            J[:, :6] = gxp.ravel()[:, None] * Bf
            J[:, 6:] = gyp.ravel()[:, None] * Bf

            H = J.T @ (J * w[:, None])
            rhs = J.T @ (w * rrp.ravel())
            tr = float(np.trace(H)) / 12.0 + 1e-12
            H[np.arange(12), np.arange(12)] += (
                ridge * tr + 1e-12 * tr + 1e-15
            )

            try:
                dp = np.linalg.solve(H, -rhs)
            except np.linalg.LinAlgError:
                continue

            du_n = float(np.clip(dp[0], -0.6, 0.6))
            dv_n = float(np.clip(dp[6], -0.6, 0.6))
            if np.isfinite(du_n) and np.isfinite(dv_n):
                U_nodes[jy, ix] = du_n
                V_nodes[jy, ix] = dv_n

    du_c = float(np.clip((U_nodes * w2).sum(), -0.7, 0.7))
    dv_c = float(np.clip((V_nodes * w2).sum(), -0.7, 0.7))

    # Mildly denoise the baseline; the wide quadratic residual carries the
    # smooth correction while sharp shear stays in this local baseline.
    Us = nd.gaussian_filter(u, 0.8, mode='nearest')
    Vs = nd.gaussian_filter(v, 0.8, mode='nearest')
    u_base = float(Us[27:37, 27:37].mean())
    v_base = float(Vs[27:37, 27:37].mean())

    u_c = float(np.clip(u_base + du_c, -11.0, 11.0))
    v_c = float(np.clip(v_base + dv_c, -11.0, 11.0))
    return u_c, v_c
