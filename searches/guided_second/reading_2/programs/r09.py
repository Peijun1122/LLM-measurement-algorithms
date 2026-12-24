import numpy as np
from scipy import ndimage as nd
from scipy import signal


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    sa = nd.gaussian_filter(A - G, 0.75, mode='nearest') - nd.gaussian_filter(A - G, 2.8, mode='nearest')
    sb = nd.gaussian_filter(B - G, 0.75, mode='nearest') - nd.gaussian_filter(B - G, 2.8, mode='nearest')
    both = np.concatenate((sa.ravel(), sb.ravel()))
    med = float(np.median(both))
    sa -= med
    sb -= med
    mad = 1.4826 * float(np.median(np.abs(both - med)))
    if mad < 1e-7:
        mad = float(np.std(both)) + 1e-7
    sa = np.clip(sa / mad, -10.0, 10.0)
    sb = np.clip(sb / mad, -10.0, 10.0)
    return sa, sb


def _match(T, S, yc, xc, r, R, w, sw):
    patch = T[yc - r:yc + r + 1, xc - r:xc + r + 1]
    if patch.shape != w.shape:
        return None
    pm = float(np.sum(w * patch) / sw)
    pt = patch - pm
    varp = float(np.sum(w * pt * pt))
    if varp < 1e-7:
        return None
    region = S[yc - r - R:yc + r + R + 1, xc - r - R:xc + r + R + 1]
    if region.shape != (2 * (r + R) + 1, 2 * (r + R) + 1):
        return None
    kernel = w * pt
    cross = signal.correlate2d(region, kernel, mode='valid')
    qsum = signal.correlate2d(region, w, mode='valid')
    qsum2 = signal.correlate2d(region * region, w, mode='valid')
    varq = np.maximum(qsum2 - qsum * qsum / sw, 1e-7)
    C = cross / (np.sqrt(varp * varq) + 1e-12)
    j, i = np.unravel_index(np.argmax(C), C.shape)
    cmax = float(C[j, i])
    if not np.isfinite(cmax) or cmax < 0.13:
        return None
    C2 = C.copy()
    C2[max(0, j - 2):min(C.shape[0], j + 3), max(0, i - 2):min(C.shape[1], i + 3)] = -2.0
    prom = cmax - (float(C2.max()) if C2.size else -2.0)
    if prom < 0.006:
        return None
    sx = _p3(C[j, i - 1], C[j, i], C[j, i + 1]) if 0 < i < C.shape[1] - 1 else 0.0
    sy = _p3(C[j - 1, i], C[j, i], C[j + 1, i]) if 0 < j < C.shape[0] - 1 else 0.0
    dx = float(i - R) + sx
    dy = float(j - R) + sy
    if abs(dx) > R - 0.3 or abs(dy) > R - 0.3 or np.hypot(dx, dy) > 8.9:
        return None
    conf = max(cmax, 0.0) ** 2 * max(prom, 1e-4)
    return dx, dy, conf


def _sym_match(T, S, yc, xc, r, R, w, sw):
    mf = _match(T, S, yc, xc, r, R, w, sw)
    mb = _match(S, T, yc, xc, r, R, w, sw)
    if mf is None and mb is None:
        return None
    if mf is None:
        return -mb[0], -mb[1], mb[2]
    if mb is None:
        return mf[0], mf[1], mf[2]
    wf, wb = mf[2], mb[2]
    ws = wf + wb + 1e-15
    return (wf * mf[0] - wb * mb[0]) / ws, (wf * mf[1] - wb * mb[1]) / ws, ws


def _affine_refine(spla, splb, yc, xc, r, w, u0, v0):
    n = spla.shape[0]
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
    Y0 = yc + yy
    X0 = xc + xx
    xn = xx / 5.0
    yn = yy / 5.0
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)

    for it in range(5):
        U = p[0] + p[1] * xn + p[2] * yn
        V = p[3] + p[4] * xn + p[5] * yn
        xa, ya = X0 - 0.5 * U, Y0 - 0.5 * V
        xb, yb = X0 + 0.5 * U, Y0 + 0.5 * V
        valid = ((xa > 1.5) & (xa < n - 2.5) & (ya > 1.5) & (ya < n - 2.5) &
                 (xb > 1.5) & (xb < n - 2.5) & (yb > 1.5) & (yb < n - 2.5))
        if int(np.sum(valid)) < 45:
            break

        Aw = nd.map_coordinates(spla, [ya, xa], order=3, mode='nearest', prefilter=False)
        Bw = nd.map_coordinates(splb, [yb, xb], order=3, mode='nearest', prefilter=False)
        gAy, gAx = np.gradient(Aw)
        gBy, gBx = np.gradient(Bw)
        gx = 0.5 * (gAx + gBx)
        gy = 0.5 * (gAy + gBy)
        res = Bw - Aw

        rv = res[valid]
        rmed = float(np.median(rv))
        sc = 1.4826 * float(np.median(np.abs(rv - rmed))) + 0.055
        rob = 1.0 / (1.0 + (res / (3.0 * sc)) ** 2)
        wt = w * valid.astype(float) * rob
        swt = float(np.sum(wt)) + 1e-12
        res = res - float(np.sum(wt * res) / swt)

        phis = (np.ones_like(xx), xn, yn)
        cols = []
        for ph in phis:
            c = gx * ph
            cols.append((c - float(np.sum(wt * c) / swt)).ravel())
        for ph in phis:
            c = gy * ph
            cols.append((c - float(np.sum(wt * c) / swt)).ravel())

        J = np.stack(cols, axis=1)
        swv = wt.ravel()
        H = J.T @ (J * swv[:, None])
        rhs = J.T @ (swv * res.ravel())
        tr = max(float(np.trace(H)), 1e-9)
        pen = np.array([1e-4, 0.028, 0.028, 1e-4, 0.028, 0.028], float) * tr + 1e-9
        H = H + np.diag(pen)
        try:
            sol = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(H, rhs, rcond=None)[0]
        if not np.all(np.isfinite(sol)):
            break

        dp = -sol
        mag = float(np.hypot(dp[0], dp[3]))
        gm = float(np.max(np.abs(dp[[1, 2, 4, 5]])))
        fac = 1.0
        if mag > 0.8:
            fac = min(fac, 0.8 / mag)
        if gm > 0.7:
            fac = min(fac, 0.7 / gm)
        dp *= fac
        p += dp
        if abs(dp[0]) + abs(dp[3]) + 0.25 * gm < 0.0025:
            break

    U = p[0] + p[1] * xn + p[2] * yn
    V = p[3] + p[4] * xn + p[5] * yn
    xa, ya = X0 - 0.5 * U, Y0 - 0.5 * V
    xb, yb = X0 + 0.5 * U, Y0 + 0.5 * V
    valid = ((xa > 1.5) & (xa < n - 2.5) & (ya > 1.5) & (ya < n - 2.5) &
             (xb > 1.5) & (xb < n - 2.5) & (yb > 1.5) & (yb < n - 2.5))
    Aw = nd.map_coordinates(spla, [ya, xa], order=3, mode='nearest', prefilter=False)
    Bw = nd.map_coordinates(splb, [yb, xb], order=3, mode='nearest', prefilter=False)
    ww = w * valid.astype(float)
    sww = float(np.sum(ww)) + 1e-12
    A0 = Aw - float(np.sum(ww * Aw) / sww)
    B0 = Bw - float(np.sum(ww * Bw) / sww)
    den = np.sqrt(float(np.sum(ww * A0 * A0)) * float(np.sum(ww * B0 * B0))) + 1e-12
    corr = float(np.sum(ww * A0 * B0) / den)
    gradamp = float(np.max(np.hypot(p[1:3], p[4:6])))
    return float(p[0]), float(p[3]), corr, gradamp


def _fft_peak(T, S):
    n = T.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(float)
    c = (n - 1) * 0.5
    win = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 23.0 ** 2))
    sw = float(win.sum()) + 1e-12
    a = (T - float(np.sum(T * win) / sw)) * win
    b = (S - float(np.sum(S * win) / sw)) * win
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real)
    mid = n // 2
    R = 11
    P = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(P), P.shape)
    dx, dy = float(i - R), float(j - R)
    if 0 < i < 2 * R:
        dx += _p3(P[j, i - 1], P[j, i], P[j, i + 1])
    if 0 < j < 2 * R:
        dy += _p3(P[j - 1, i], P[j, i], P[j + 1, i])
    return dx, dy


def _fallback(sa, sb):
    f = _fft_peak(sa, sb)
    b = _fft_peak(sb, sa)
    return 0.5 * (f[0] - b[0]), 0.5 * (f[1] - b[1])


def _fit_component(D, z, base, deg):
    w = np.maximum(base.copy(), 0.0)
    mx = float(w.max()) if w.size else 0.0
    if mx <= 0.0:
        w = np.ones_like(w)
    else:
        w /= mx
    coef = np.zeros(D.shape[1], float)
    for _ in range(4):
        H = D.T @ (D * w[:, None])
        tr = max(float(np.trace(H)), 1e-9)
        if deg == 2:
            pen = np.array([1e-7, 1e-6, 1e-6, 0.018, 0.018, 0.018], float) * tr + 1e-11
            H = H + np.diag(pen)
        elif deg == 1:
            H = H + np.eye(D.shape[1]) * (1e-6 * tr + 1e-11)
        else:
            H = H + np.eye(1) * (1e-9 * tr + 1e-12)
        rhs = D.T @ (w * z)
        try:
            coef = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(H, rhs, rcond=None)[0]
        res = z - D @ coef
        sc = 1.4826 * float(np.median(np.abs(res - np.median(res)))) + 0.035
        lim = 3.0 * sc
        rw = np.ones_like(res)
        big = np.abs(res) > lim
        rw[big] = (lim / (np.abs(res[big]) + 1e-9)) ** 2
        w = np.maximum(w * rw, 1e-9)
    return coef


def estimate(A, B, G):
    sa, sb = _prep(A, B, G)
    n = sa.shape[0]
    c0 = 63.5

    r, R = 8, 9
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
    rho = np.hypot(xx, yy)
    w = np.exp(-(xx * xx + yy * yy) / (2.0 * 3.6 ** 2))
    w *= 0.5 * (1.0 + np.cos(np.pi * np.clip((rho - (r - 2.0)) / 2.0, 0.0, 1.0)))
    sw = float(w.sum()) + 1e-12
    var_patch = float(np.sum(w * xx * xx) / sw)

    spla = nd.spline_filter(sa, order=3, mode='nearest')
    splb = nd.spline_filter(sb, order=3, mode='nearest')

    offs = [(0, 0),
            (0, -7), (0, 7), (-7, 0), (7, 0),
            (-7, -7), (-7, 7), (7, -7), (7, 7),
            (0, -13), (0, 13), (-13, 0), (13, 0)]

    px, py, pu, pv, pw = [], [], [], [], []
    for oy, ox in offs:
        yc = 64 + oy
        xc = 64 + ox
        m = _sym_match(sa, sb, yc, xc, r, R, w, sw)
        if m is None:
            continue
        u0, v0, conf = m
        ua, va, corr, gamp = _affine_refine(spla, splb, yc, xc, r, w, u0, v0)
        use_aff = (np.isfinite(ua) and np.isfinite(va) and corr > 0.09 and
                   np.hypot(ua, va) < 9.4 and np.hypot(ua - u0, va - v0) < 2.2 and gamp < 4.5)
        if use_aff:
            du, dv = ua, va
            q = max(corr, 0.0) ** 2
        else:
            du, dv = u0, v0
            q = 0.12
        px.append(xc - c0)
        py.append(yc - c0)
        pu.append(du)
        pv.append(dv)
        pw.append(max(conf, 1e-6) * q)

    if len(px) < 3:
        return _fallback(sa, sb)

    xr = np.asarray(px, float)
    yr = np.asarray(py, float)
    zu = np.asarray(pu, float)
    zv = np.asarray(pv, float)
    base = np.asarray(pw, float)
    base *= np.exp(-(xr * xr + yr * yr) / (2.0 * 11.0 ** 2))

    scale = 10.0
    X, Y = xr / scale, yr / scale
    m = len(X)
    if m >= 8:
        deg = 2
        D = np.stack([np.ones(m), X, Y, X * X, X * Y, Y * Y], axis=1)
    elif m >= 4:
        deg = 1
        D = np.stack([np.ones(m), X, Y], axis=1)
    else:
        deg = 0
        D = np.ones((m, 1), float)

    cu = _fit_component(D, zu, base, deg)
    cv = _fit_component(D, zv, base, deg)
    if deg == 2:
        corr2 = (8.25 - var_patch) / (scale * scale)
        u0 = float(cu[0] + (cu[3] + cu[5]) * corr2)
        v0 = float(cv[0] + (cv[3] + cv[5]) * corr2)
    else:
        u0, v0 = float(cu[0]), float(cv[0])

    if (not np.isfinite(u0)) or (not np.isfinite(v0)) or np.hypot(u0, v0) > 9.8:
        return _fallback(sa, sb)
    return u0, v0
