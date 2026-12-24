import numpy as np
from scipy import ndimage as nd


def _parabola(l, m, r):
    d = l - 2.0 * m + r
    if not np.isfinite(d) or d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _particle_weight(F, G):
    d = F - G
    fine = nd.gaussian_filter(d, 0.65, mode='nearest')
    broad = nd.gaussian_filter(d, 2.30, mode='nearest')
    h = fine - broad
    med = float(np.median(h))
    mad = 1.4826 * float(np.median(np.abs(h - med))) + 1e-9
    z = (h - med) / mad
    pos = np.clip(z - 1.15, 0.0, 8.0)
    e = nd.gaussian_filter(pos, 1.05, mode='nearest')
    return np.clip(e / 1.25, 0.0, 1.0).astype(float)


def _background_fraction(a, b, g, wa, wb):
    n = a.shape[0]
    c = (n - 1) * 0.5
    Y, X = np.mgrid[:n, :n].astype(float)
    r2 = (X - c) ** 2 + (Y - c) ** 2
    w = np.exp(-r2 / (2.0 * 7.5 * 7.5))

    gs = nd.gaussian_filter(g, 0.8, mode='nearest')
    gy, gx = np.gradient(gs)
    eb = float(np.mean(w * (gx * gx + gy * gy)))

    pa = nd.gaussian_filter(a - g, 0.8, mode='nearest')
    pb = nd.gaussian_filter(b - g, 0.8, mode='nearest')
    pay, pax = np.gradient(pa)
    pby, pbx = np.gradient(pb)
    ka = 0.15 + 0.85 * wa
    kb = 0.15 + 0.85 * wb
    ea = float(np.mean(w * ka * (pax * pax + pay * pay)))
    eb_p = float(np.mean(w * kb * (pbx * pbx + pby * pby)))
    ep = 0.5 * (ea + eb_p)

    if eb <= 1e-12 or ep <= 0.0:
        return 0.0
    ratio = np.sqrt(ep / eb)
    return float(np.clip(1.0 - 0.80 * ratio, 0.0, 0.85))


def _init_shift(a, b, wa, wb):
    n = a.shape[0]
    c = (n - 1) * 0.5
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * 8.5 * 8.5))

    ka = 0.18 + 0.82 * wa
    kb = 0.18 + 0.82 * wb
    aw = (a - float(a.mean())) * w * ka
    bw = (b - float(b.mean())) * kb
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw)).real
    )

    mid = n // 2
    R = 10
    sub = corr[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(sub), sub.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    u = (i - R) + _parabola(sub[j, i - 1], sub[j, i], sub[j, i + 1])
    v = (j - R) + _parabola(sub[j - 1, i], sub[j, i], sub[j + 1, i])
    return float(u), float(v)


def _lk_quad(a0, b0, wa0, wb0):
    n = a0.shape[0]
    c = (n - 1) * 0.5
    Y, X = np.mgrid[:n, :n].astype(float)
    dx = X - c
    dy = Y - c
    Xf = X.ravel()
    Yf = Y.ravel()
    xs = (dx / 10.0).ravel()
    ys = (dy / 10.0).ravel()

    Bmat = np.column_stack((
        np.ones(n * n), xs, ys, xs * xs, xs * ys, ys * ys
    ))

    u0, v0 = _init_shift(a0, b0, wa0, wb0)
    p = np.zeros(12, dtype=float)
    p[0] = u0
    p[6] = v0

    stages = ((1.5, 5, 7.5), (0.9, 5, 8.5), (0.0, 6, 9.0))
    reg_diag = np.array(
        [1.0, 1.0, 1.0, 3.0, 3.0, 3.0,
         1.0, 1.0, 1.0, 3.0, 3.0, 3.0], dtype=float
    )
    r2 = ((X - c) ** 2 + (Y - c) ** 2).ravel()
    wa = np.clip(wa0.ravel(), 0.0, 1.0)
    wb_raw = np.clip(wb0, 0.0, 1.0)
    floor = 0.12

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
        w0 = np.exp(-r2 / (2.0 * sigma_w * sigma_w))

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

            wbw = nd.map_coordinates(
                wb_raw, [yy, xx], order=1, prefilter=False, mode='nearest'
            ).ravel()
            feature_w = 0.5 * (wa + wbw)
            kernel_w = floor + (1.0 - floor) * np.clip(feature_w, 0.0, 1.0)

            active = w0 * inside * kernel_w
            denom = float(active.sum()) + 1e-12
            sc = np.sqrt(float((active * res * res).sum()) / denom) + 1e-9
            w = active / (1.0 + (res / (2.0 * sc)) ** 2)

            wgx = w * gx
            wgy = w * gy

            Huu = Bmat.T @ (Bmat * (wgx * gx)[:, None])
            Huv = Bmat.T @ (Bmat * (wgx * gy)[:, None])
            Hvv = Bmat.T @ (Bmat * (wgy * gy)[:, None])
            H = np.empty((12, 12), dtype=float)
            H[:6, :6] = Huu
            H[:6, 6:] = Huv
            H[6:, :6] = Huv.T
            H[6:, 6:] = Hvv

            gvec = np.empty(12, dtype=float)
            gvec[:6] = Bmat.T @ (wgx * res)
            gvec[6:] = Bmat.T @ (wgy * res)

            tr = float(np.trace(H)) + 1e-12
            H += np.diag(1e-4 * tr * reg_diag + 1e-8)

            try:
                dp = -np.linalg.solve(H, gvec)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, gvec, rcond=None)[0]

            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[6] = np.clip(dp[6], -1.0, 1.0)
            for k in (1, 2, 7, 8):
                dp[k] = np.clip(dp[k], -0.5, 0.5)
            for k in (3, 4, 5, 9, 10, 11):
                dp[k] = np.clip(dp[k], -0.25, 0.25)

            p += dp
            p[0] = float(np.clip(p[0], -12.0, 12.0))
            p[6] = float(np.clip(p[6], -12.0, 12.0))

            if abs(dp[0]) + abs(dp[6]) < 1e-3 and float(np.linalg.norm(dp)) < 0.02:
                break

    q = 0.0825
    u_mean = p[0] + q * (p[3] + p[5])
    v_mean = p[6] + q * (p[9] + p[11])
    return float(u_mean), float(v_mean)


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    n = 64
    k = (A.shape[0] - n) // 2
    sl = slice(k, k + n)
    a = A[sl, sl]
    b = B[sl, sl]
    g = G[sl, sl]

    wa = _particle_weight(a, g)
    wb = _particle_weight(b, g)

    alpha = _background_fraction(a, b, g, wa, wb)
    a_sig = a - alpha * g
    b_sig = b - alpha * g

    uf, vf = _lk_quad(a_sig, b_sig, wa, wb)
    ub, vb = _lk_quad(b_sig, a_sig, wb, wa)

    u = 0.5 * (uf - ub)
    v = 0.5 * (vf - vb)
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))
