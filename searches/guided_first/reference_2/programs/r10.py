import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-14:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.7, 0.7))


def _corr_init(C, D, crop=64, sig=10.0, R=9):
    n0 = C.shape[0]
    st = (n0 - crop) // 2
    Cc = C[st:st + crop, st:st + crop]
    Dc = D[st:st + crop, st:st + crop]
    yy, xx = np.mgrid[:crop, :crop].astype(float)
    c = (crop - 1) / 2.0
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * sig * sig))
    a = (Cc - Cc.mean()) * w
    b = Dc - Dc.mean()
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    mid = crop // 2
    S = corr[mid - R:mid + R + 1, mid - R:mid + R + 1]
    iy, ix = np.unravel_index(np.argmax(S), S.shape)
    iy = int(min(max(iy, 1), 2 * R - 1))
    ix = int(min(max(ix, 1), 2 * R - 1))
    u = (ix - R) + _p3(S[iy, ix - 1], S[iy, ix], S[iy, ix + 1])
    v = (iy - R) + _p3(S[iy - 1, ix], S[iy, ix], S[iy + 1, ix])
    return float(u), float(v)


def _affine_fit(C, D, u0, v0):
    n = 64
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)
    xf = (Xg - 63.5) / 10.0
    yf = (Yg - 63.5) / 10.0
    F = np.stack([np.ones_like(xf), xf, yf], axis=-1).reshape(-1, 3)
    N = F.shape[0]
    rr = (Xg - 63.5) ** 2 + (Yg - 63.5) ** 2
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], dtype=float)

    levels = ((1.40, 10.0, 4), (0.75, 8.5, 4), (0.25, 8.0, 4))
    for sg, sigw, iters in levels:
        af = nd.gaussian_filter(C, sg, mode='nearest')
        bf = nd.gaussian_filter(D, sg, mode='nearest')
        a = af[st:st + n, st:st + n]
        ay, ax = np.gradient(a)
        axf = ax.ravel()
        ayf = ay.ravel()
        w0 = np.exp(-rr / (2.0 * sigw * sigw)).ravel()
        order = 1 if sg > 0.55 else 3

        for _ in range(iters):
            U = (F @ p[:3]).reshape(n, n)
            V = (F @ p[3:]).reshape(n, n)
            yy = Yg + V
            xx = Xg + U
            bw = nd.map_coordinates(bf, [yy, xx], order=order, mode='nearest')
            gy, gx = np.gradient(bw)
            r = bw - a
            inside = ((yy >= 0.0) & (yy <= 127.0) &
                      (xx >= 0.0) & (xx <= 127.0)).ravel()
            wb = w0 * inside.astype(float)
            den = float(wb.sum())
            if den < 20.0:
                break
            rf = r.ravel()
            rms = np.sqrt(float((wb * rf * rf).sum()) / den) + 1e-9
            w = wb / (1.0 + (rf / (2.25 * rms)) ** 2)

            gxf = 0.5 * (axf + gx.ravel())
            gyf = 0.5 * (ayf + gy.ravel())
            J = np.empty((N, 6), dtype=float)
            J[:, :3] = gxf[:, None] * F
            J[:, 3:] = gyf[:, None] * F
            Jw = J * w[:, None]
            H = J.T @ Jw
            rhs = -(J.T @ (w * rf))
            tr = float(np.trace(H)) / 6.0 + 1e-12
            H[np.diag_indices(6)] += 1e-5 * tr + 1e-12

            try:
                dp = np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp, _, _, _ = np.linalg.lstsq(H, rhs, rcond=None)
            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -1.2, 1.2)
            dp[3] = np.clip(dp[3], -1.2, 1.2)
            dp[1:3] = np.clip(dp[1:3], -0.5, 0.5)
            dp[4:6] = np.clip(dp[4:6], -0.5, 0.5)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 5e-4:
                break
    return p


def _patch_measure(Ps_list, Qs_list, Yg, Xg, cx, cy, sigw, coarse_U, coarse_V):
    half = 15
    w = 2 * half + 1
    y0 = int(round(cy)) - half
    x0 = int(round(cx)) - half
    y1 = y0 + w
    x1 = x0 + w
    ys = np.arange(y0, y1, dtype=float)
    xs = np.arange(x0, x1, dtype=float)
    Yl, Xl = np.meshgrid(ys, xs, indexing='ij')
    wy = np.exp(-((ys - cy) ** 2) / (2.0 * sigw * sigw))
    wx = np.exp(-((xs - cx) ** 2) / (2.0 * sigw * sigw))
    baseW = np.outer(wy, wx)
    sw = float(baseW.sum()) + 1e-12
    baseW /= sw

    V0p = coarse_V[y0:y1, x0:x1]
    U0p = coarse_U[y0:y1, x0:x1]
    ybase = Yl + V0p
    xbase = Xl + U0p

    du = 0.0
    dv = 0.0
    last_bw = None
    last_gx = None
    last_gy = None

    for Ps, Qs, sg in Ps_list:
        a = Ps[y0:y1, x0:x1]
        ay, ax = np.gradient(a)
        order = 1 if sg > 0.55 else 3
        iters = 3 if sg > 0.35 else 2
        clipv = 1.35 if sg > 0.8 else (0.9 if sg > 0.4 else 0.6)

        for _ in range(iters):
            yy = ybase + dv
            xx = xbase + du
            bw = nd.map_coordinates(Qs, [yy, xx], order=order, mode='nearest')
            gyb, gxb = np.gradient(bw)
            r = bw - a
            inside = ((yy >= 0.0) & (yy <= 127.0) &
                      (xx >= 0.0) & (xx <= 127.0))
            wb = baseW * inside.astype(float)
            den = float(wb.sum())
            if den < 0.05:
                return None
            rms = np.sqrt(float((wb * r * r).sum()) / den) + 1e-9
            rob = 1.0 / (1.0 + (r / (2.6 * rms)) ** 2)
            ww = wb * rob

            gx = 0.5 * (ax + gxb)
            gy = 0.5 * (ay + gyb)
            hxx = float((ww * gx * gx).sum())
            hxy = float((ww * gx * gy).sum())
            hyy = float((ww * gy * gy).sum())
            bx = float((ww * gx * r).sum())
            by = float((ww * gy * r).sum())
            det = hxx * hyy - hxy * hxy
            tr = hxx + hyy
            if tr < 1e-12:
                return None
            det += 1e-7 * tr * tr + 1e-14
            ddu = -(hyy * bx - hxy * by) / det
            ddv = (hxy * bx - hxx * by) / det
            if not (np.isfinite(ddu) and np.isfinite(ddv)):
                return None
            ddu = float(np.clip(ddu, -clipv, clipv))
            ddv = float(np.clip(ddv, -clipv, clipv))
            du += ddu
            dv += ddv
            last_bw = bw
            last_gx = gx
            last_gy = gy

    if last_bw is None or abs(du) > 4.5 or abs(dv) > 4.5:
        return None

    yy = ybase + dv
    xx = xbase + du
    bw = nd.map_coordinates(Qs_list[-1][1], [yy, xx], order=3, mode='nearest')
    gy, gx = np.gradient(bw)
    a = Ps_list[-1][0][y0:y1, x0:x1]
    inside = ((yy >= 0.0) & (yy <= 127.0) &
              (xx >= 0.0) & (xx <= 127.0))
    ww = baseW * inside.astype(float)
    sw2 = float(ww.sum())
    if sw2 < 0.05:
        return None
    ma = float((ww * a).sum()) / sw2
    mb = float((ww * bw).sum()) / sw2
    da = a - ma
    db = bw - mb
    va = float((ww * da * da).sum())
    vb = float((ww * db * db).sum())
    if va < 1e-12 or vb < 1e-12:
        return None
    corr = float((ww * da * db).sum()) / np.sqrt(va * vb)
    corr = float(np.clip(corr, 0.0, 1.0))
    trace = float((ww * (gx * gx + gy * gy)).sum()) / sw2
    return float(du), float(dv), corr, trace


def _fit_quadratic(rows, sigw, sig_space=20.0):
    if len(rows) < 8:
        return None
    arr = np.asarray(rows, dtype=float)
    cx = arr[:, 0]
    cy = arr[:, 1]
    du = arr[:, 2]
    dv = arr[:, 3]
    corr = np.clip(arr[:, 4], 0.0, 1.0)
    trace = np.maximum(arr[:, 5], 0.0)

    xn = (cx - 63.5) / 20.0
    yn = (cy - 63.5) / 20.0
    kappa = (sigw * sigw) / 400.0
    B = np.stack([
        np.ones_like(xn), xn, yn,
        xn * xn + kappa, xn * yn, yn * yn + kappa
    ], axis=1)
    Z = np.stack([du, dv], axis=1)

    medtr = float(np.median(trace)) + 1e-12
    qtr = np.clip(trace / (0.35 * medtr), 0.0, 1.0)
    r2 = (cx - 63.5) ** 2 + (cy - 63.5) ** 2
    spatial = np.exp(-r2 / (2.0 * sig_space * sig_space)) + 0.015
    base = spatial * (0.05 + 0.95 * corr * corr) * (0.15 + 0.85 * qtr)

    w = base.copy()
    coef = None
    for it in range(6):
        ww = np.sqrt(np.maximum(w, 1e-12))[:, None]
        Bw = B * ww
        Zw = Z * ww
        H = Bw.T @ Bw
        tr = float(np.trace(H)) / 6.0 + 1e-12
        reg = np.array([0.0, 1e-5, 1e-5, 4e-4, 4e-4, 4e-4]) * tr
        H = H + np.diag(reg + 1e-12)
        rhs = Bw.T @ Zw
        try:
            coef = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            coef, _, _, _ = np.linalg.lstsq(H, rhs, rcond=None)
        if not np.all(np.isfinite(coef)):
            return None
        if it == 5:
            break
        res = Z - B @ coef
        rr = np.sqrt(res[:, 0] ** 2 + res[:, 1] ** 2)
        med = float(np.median(rr))
        tau = max(1.4826 * med, 0.055)
        rob = 1.0 / (1.0 + (rr / (2.2 * tau)) ** 2)
        w = base * rob
    return coef


def _eval_total(X, Y, p, coef):
    xf = (X - 63.5) / 10.0
    yf = (Y - 63.5) / 10.0
    U = p[0] + p[1] * xf + p[2] * yf
    V = p[3] + p[4] * xf + p[5] * yf
    if coef is not None:
        xn = (X - 63.5) / 20.0
        yn = (Y - 63.5) / 20.0
        B = np.stack([
            np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn
        ], axis=-1)
        U = U + B @ coef[:, 0]
        V = V + B @ coef[:, 1]
    return U, V


def _score(Cb, Db, p, coef):
    n = 72
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)
    U, V = _eval_total(Xg, Yg, p, coef)
    bw = nd.map_coordinates(Db, [Yg + V, Xg + U], order=3, mode='nearest')
    a = Cb[st:st + n, st:st + n]
    sig = 8.5
    w = np.exp(-((Xg - 63.5) ** 2 + (Yg - 63.5) ** 2) / (2.0 * sig * sig))
    sw = float(w.sum()) + 1e-12
    ma = float((w * a).sum()) / sw
    mb = float((w * bw).sum()) / sw
    da = a - ma
    db = bw - mb
    va = float((w * da * da).sum())
    vb = float((w * db * db).sum())
    if va < 1e-12 or vb < 1e-12:
        return -1e9
    cc = float((w * da * db).sum()) / np.sqrt(va * vb)
    return cc if np.isfinite(cc) else -1e9


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    P = A - G
    Q = B - G
    P = P - nd.gaussian_filter(P, 12.0, mode='nearest')
    Q = Q - nd.gaussian_filter(Q, 12.0, mode='nearest')
    P -= np.median(P)
    Q -= np.median(Q)

    Cb = nd.gaussian_filter(P, 0.55, mode='nearest') - \
         nd.gaussian_filter(P, 4.0, mode='nearest')
    Db = nd.gaussian_filter(Q, 0.55, mode='nearest') - \
         nd.gaussian_filter(Q, 4.0, mode='nearest')
    Cb -= np.median(Cb)
    Db -= np.median(Db)

    u0, v0 = _corr_init(P, Q, crop=64, sig=10.0, R=9)
    p = _affine_fit(P, Q, u0, v0)

    Yg, Xg = np.mgrid[:128, :128].astype(float)
    xf = (Xg - 63.5) / 10.0
    yf = (Yg - 63.5) / 10.0
    coarse_U = p[0] + p[1] * xf + p[2] * yf
    coarse_V = p[3] + p[4] * xf + p[5] * yf

    sgs = (1.15, 0.52, 0.22)
    Ps_list = [(nd.gaussian_filter(P, s, mode='nearest'),
                nd.gaussian_filter(Q, s, mode='nearest'), s) for s in sgs]

    sigw = 7.0
    rows = []
    offsets = (-20.0, -10.0, 0.0, 10.0, 20.0)
    for oy in offsets:
        for ox in offsets:
            cx = 63.5 + ox
            cy = 63.5 + oy
            res = _patch_measure(Ps_list, Ps_list, Yg, Xg, cx, cy, sigw,
                                 coarse_U, coarse_V)
            if res is not None:
                rows.append((cx, cy, res[0], res[1], res[2], res[3]))

    coef = None
    if len(rows) >= 8:
        coef = _fit_quadratic(rows, sigw=sigw, sig_space=20.0)

    uc = float(p[0])
    vc = float(p[3])

    if coef is None:
        u, v = uc, vc
    else:
        # Analytic mean over the central 10 x 10 pixels: E[xn^2] = 8.25/400.
        cur = 8.25 / 400.0
        ur = float(coef[0, 0] + (coef[3, 0] + coef[5, 0]) * cur)
        vr = float(coef[0, 1] + (coef[3, 1] + coef[5, 1]) * cur)
        ucand = uc + ur
        vcand = vc + vr

        sc0 = _score(Cb, Db, p, None)
        sc1 = _score(Cb, Db, p, coef)
        if (np.isfinite(ucand) and np.isfinite(vcand) and
                abs(ur) < 3.5 and abs(vr) < 3.5 and
                sc1 >= sc0 - 0.00025):
            u, v = ucand, vcand
        else:
            u, v = uc, vc

    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 12.0 or abs(v) > 12.0:
        u, v = u0, v0
    return float(u), float(v)
