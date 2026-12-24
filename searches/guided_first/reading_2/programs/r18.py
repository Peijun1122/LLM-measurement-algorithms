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


def _peak(sub, R):
    j, i = np.unravel_index(np.argmax(sub), sub.shape)
    jc = int(np.clip(j, 1, 2 * R - 1))
    ic = int(np.clip(i, 1, 2 * R - 1))
    u = (ic - R) + _parabola(sub[jc, ic - 1], sub[jc, ic], sub[jc, ic + 1])
    v = (jc - R) + _parabola(sub[jc - 1, ic], sub[jc, ic], sub[jc + 1, ic])
    return float(u), float(v), int(j), int(i)


def _init_shift(a, b, wa, wb):
    n = a.shape[0]
    c = (n - 1) * 0.5
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * 8.5 * 8.5))

    # Original r13 raw/soft-particle correlation.
    ka = 0.18 + 0.82 * wa
    kb = 0.18 + 0.82 * wb
    aw = (a - float(a.mean())) * w * ka
    bw = (b - float(b.mean())) * kb
    cr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aw)) * np.fft.fft2(bw)).real
    )

    # Particle-map correlation used only as a rescue from a zero/static peak.
    pa = w * (wa - float(wa.mean()))
    pb = wb - float(wb.mean())
    cp = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(pa)) * np.fft.fft2(pb)).real
    )

    mid = n // 2
    R = 10
    sr = cr[mid - R:mid + R + 1, mid - R:mid + R + 1]
    sp = cp[mid - R:mid + R + 1, mid - R:mid + R + 1]
    ur, vr, jr, ir = _peak(sr, R)

    jp, ip = np.unravel_index(np.argmax(sp), sp.shape)
    jp = int(jp)
    ip = int(ip)
    if 0 < jp < 2 * R and 0 < ip < 2 * R:
        val = float(sp[jp, ip])
        mask = np.ones(sp.shape, dtype=bool)
        mask[max(0, jp - 2):jp + 3, max(0, ip - 2):ip + 3] = False
        side = sp[mask]
        rms = float(np.sqrt(np.mean(side * side))) + 1e-12 if side.size else 1e-12
        z = val / rms
        up, vp, _, _ = _peak(sp, R)
        mass = 0.5 * (float((wa * w).sum()) + float((wb * w).sum()))
        if (mass > 3.0 and val > 1e-10 and z > 3.0 and
                ur * ur + vr * vr < 2.25 and
                up * up + vp * vp > 4.0):
            return up, vp

    return ur, vr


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
    N = n * n

    Bmat = np.column_stack((
        np.ones(N), xs, ys, xs * xs, xs * ys, ys * ys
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
            wr = w * res

            Huu = Bmat.T @ (Bmat * (wgx * gx)[:, None])
            Huv = Bmat.T @ (Bmat * (wgx * gy)[:, None])
            Hvv = Bmat.T @ (Bmat * (wgy * gy)[:, None])
            H = np.empty((12, 12), dtype=float)
            H[:6, :6] = Huu
            H[:6, 6:] = Huv
            H[6:, :6] = Huv.T
            H[6:, 6:] = Hvv

            g = np.empty(12, dtype=float)
            g[:6] = Bmat.T @ (wgx * res)
            g[6:] = Bmat.T @ (wgy * res)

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

    n = 48
    k = (A.shape[0] - n) // 2
    sl = slice(k, k + n)
    a = A[sl, sl]
    b = B[sl, sl]
    g = G[sl, sl]

    wa = _particle_weight(a, g)
    wb = _particle_weight(b, g)

    uf, vf = _lk_quad(a, b, wa, wb)
    ub, vb = _lk_quad(b, a, wb, wa)

    u = 0.5 * (uf - ub)
    v = 0.5 * (vf - vb)
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))
