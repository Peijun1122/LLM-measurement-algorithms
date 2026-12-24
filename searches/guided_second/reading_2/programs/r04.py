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
    ra = A - G
    rb = B - G

    sa = nd.gaussian_filter(ra, 0.75, mode='nearest') - nd.gaussian_filter(ra, 2.8, mode='nearest')
    sb = nd.gaussian_filter(rb, 0.75, mode='nearest') - nd.gaussian_filter(rb, 2.8, mode='nearest')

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
    varq = qsum2 - qsum * qsum / sw
    varq = np.maximum(varq, 1e-7)
    C = cross / (np.sqrt(varp * varq) + 1e-12)

    j, i = np.unravel_index(np.argmax(C), C.shape)
    cmax = float(C[j, i])
    if not np.isfinite(cmax) or cmax < 0.14:
        return None

    C2 = C.copy()
    y0, y1 = max(0, j - 2), min(C.shape[0], j + 3)
    x0, x1 = max(0, i - 2), min(C.shape[1], i + 3)
    C2[y0:y1, x0:x1] = -2.0
    second = float(C2.max()) if C2.size else -2.0
    prom = cmax - second
    if prom < 0.008:
        return None

    sx = _p3(C[j, i - 1], C[j, i], C[j, i + 1]) if 0 < i < C.shape[1] - 1 else 0.0
    sy = _p3(C[j - 1, i], C[j, i], C[j + 1, i]) if 0 < j < C.shape[0] - 1 else 0.0
    dx = float(i - R) + sx
    dy = float(j - R) + sy
    if abs(dx) > R - 0.35 or abs(dy) > R - 0.35 or np.hypot(dx, dy) > 8.85:
        return None

    conf = max(cmax, 0.0) ** 2 * max(prom, 1e-4)
    return dx, dy, conf


def _fft_peak(T, S):
    n = T.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(float)
    c = (n - 1) * 0.5
    win = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 23.0 ** 2))
    sw = float(win.sum()) + 1e-12
    a = (T - np.sum(T * win) / sw) * win
    b = (S - np.sum(S * win) / sw) * win
    F = np.conj(np.fft.fft2(a)) * np.fft.fft2(b)
    C = np.fft.fftshift(np.fft.ifft2(F).real)
    mid = n // 2
    R = 11
    P = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(P), P.shape)
    dx = float(i - R)
    dy = float(j - R)
    if 0 < i < 2 * R:
        dx += _p3(P[j, i - 1], P[j, i], P[j, i + 1])
    if 0 < j < 2 * R:
        dy += _p3(P[j - 1, i], P[j, i], P[j + 1, i])
    return dx, dy


def _fallback(sa, sb):
    f = _fft_peak(sa, sb)
    b = _fft_peak(sb, sa)
    return 0.5 * (f[0] - b[0]), 0.5 * (f[1] - b[1])


def _fit_init(xr, yr, zu, zv, base, deg, scale=12.0):
    X = xr / scale
    Y = yr / scale
    m = len(X)

    if deg == 0:
        sw = float(np.sum(base)) + 1e-15
        cu = np.zeros(6, float)
        cv = np.zeros(6, float)
        cu[0] = float(np.sum(base * zu) / sw)
        cv[0] = float(np.sum(base * zv) / sw)
        return cu, cv

    if deg == 1:
        D = np.stack([np.ones(m), X, Y], axis=1)
        pen0 = np.array([1e-7, 1e-5, 1e-5], float)
    else:
        D = np.stack([np.ones(m), X, Y, X * X, X * Y, Y * Y], axis=1)
        pen0 = np.array([1e-7, 1e-5, 1e-5, 0.015, 0.015, 0.015], float)

    p = D.shape[1]
    cu = np.zeros(6, float)
    cv = np.zeros(6, float)

    for z, out in ((zu, cu), (zv, cv)):
        w = base.copy()
        coef = np.zeros(p, float)
        for _ in range(3):
            H = D.T @ (D * w[:, None])
            tr = max(float(np.trace(H)), 1e-9)
            H = H + np.diag(pen0 * tr + 1e-12)
            rhs = D.T @ (w * z)
            try:
                coef = np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                coef = np.linalg.lstsq(H, rhs, rcond=None)[0]
            res = z - D @ coef
            sc = 1.4826 * float(np.median(np.abs(res - np.median(res)))) + 0.04
            lim = 3.0 * sc
            rw = np.ones_like(res)
            big = np.abs(res) > lim
            rw[big] = (lim / (np.abs(res[big]) + 1e-9)) ** 2
            w = base * rw
        out[:p] = coef
    return cu, cv


def _center_value(cu, cv, deg):
    if deg == 2:
        m2 = 8.25 / (12.0 * 12.0)
        return float(cu[0] + (cu[3] + cu[5]) * m2), float(cv[0] + (cv[3] + cv[5]) * m2)
    return float(cu[0]), float(cv[0])


def estimate(A, B, G):
    sa, sb = _prep(A, B, G)
    n = sa.shape[0]
    c0 = (n - 1) * 0.5

    r, R = 8, 9
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
    rho = np.hypot(xx, yy)
    w = np.exp(-(xx * xx + yy * yy) / (2.0 * 3.6 ** 2))
    taper = 0.5 * (1.0 + np.cos(np.pi * np.clip((rho - (r - 2.0)) / 2.0, 0.0, 1.0)))
    w *= taper
    sw = float(w.sum()) + 1e-12

    offs = [(0, 0),
            (-6, 0), (6, 0), (0, -6), (0, 6),
            (-12, 0), (12, 0), (0, -12), (0, 12),
            (-6, -6), (-6, 6), (6, -6), (6, 6),
            (-12, -12), (-12, 12), (12, -12), (12, 12)]

    px, py, pu, pv, pw = [], [], [], [], []
    for oy, ox in offs:
        yc = 64 + oy
        xc = 64 + ox
        mf = _match(sa, sb, yc, xc, r, R, w, sw)
        mb = _match(sb, sa, yc, xc, r, R, w, sw)
        if mf is None and mb is None:
            continue
        if mf is None:
            dx, dy, conf = -mb[0], -mb[1], mb[2]
        elif mb is None:
            dx, dy, conf = mf[0], mf[1], mf[2]
        else:
            wf, wb = mf[2], mb[2]
            ws = wf + wb + 1e-15
            dx = (wf * mf[0] - wb * mb[0]) / ws
            dy = (wf * mf[1] - wb * mb[1]) / ws
            conf = ws
        if np.isfinite(dx) and np.isfinite(dy):
            px.append(xc - c0)
            py.append(yc - c0)
            pu.append(dx)
            pv.append(dy)
            pw.append(conf)

    m = len(px)
    if m >= 8:
        deg = 2
    elif m >= 3:
        deg = 1
    else:
        deg = 0

    if m == 0:
        fu, fv = _fallback(sa, sb)
        cu = np.zeros(6, float)
        cv = np.zeros(6, float)
        cu[0], cv[0] = fu, fv
    else:
        xr = np.asarray(px, float)
        yr = np.asarray(py, float)
        zu = np.asarray(pu, float)
        zv = np.asarray(pv, float)
        base = np.asarray(pw, float)
        base *= np.exp(-(xr * xr + yr * yr) / (2.0 * 12.0 ** 2))
        mx = float(base.max()) + 1e-15
        base /= mx
        cu, cv = _fit_init(xr, yr, zu, zv, base, deg, 12.0)

    init_u, init_v = _center_value(cu, cv, deg)

    # Symmetric continuous midpoint registration over the central region.
    lo, hi = 38, 90
    Y, X = np.mgrid[lo:hi, lo:hi].astype(float)
    x = (X - c0) / 12.0
    y = (Y - c0) / 12.0
    one = np.ones_like(X)
    if deg == 2:
        phis = [one, x, y, x * x, x * y, y * y]
    elif deg == 1:
        phis = [one, x, y]
    else:
        phis = [one]
    p = len(phis)

    sig_sp = 12.5
    w0 = np.exp(-((X - c0) ** 2 + (Y - c0) ** 2) / (2.0 * sig_sp * sig_sp))

    spla = nd.spline_filter(sa, order=3, mode='nearest')
    splb = nd.spline_filter(sb, order=3, mode='nearest')

    if deg == 2:
        pen0 = np.array([1e-7, 1e-5, 1e-5, 0.003, 0.003, 0.003], float)
    elif deg == 1:
        pen0 = np.array([1e-7, 1e-5, 1e-5], float)
    else:
        pen0 = np.array([1e-7], float)

    for it in range(7):
        du = np.zeros_like(X)
        dv = np.zeros_like(X)
        for k in range(p):
            du += cu[k] * phis[k]
            dv += cv[k] * phis[k]

        yb = Y + 0.5 * dv
        xb = X + 0.5 * du
        ya = Y - 0.5 * dv
        xa = X - 0.5 * du

        valid = ((yb >= 3.0) & (yb <= n - 4.0) & (xb >= 3.0) & (xb <= n - 4.0) &
                 (ya >= 3.0) & (ya <= n - 4.0) & (xa >= 3.0) & (xa <= n - 4.0))
        if int(np.sum(valid)) < 150:
            break

        Bw = nd.map_coordinates(splb, [yb, xb], order=3, mode='nearest', prefilter=False)
        Aw = nd.map_coordinates(spla, [ya, xa], order=3, mode='nearest', prefilter=False)

        rres = Bw - Aw
        gBy, gBx = np.gradient(Bw)
        gAy, gAx = np.gradient(Aw)
        gx = 0.5 * (gAx + gBx)
        gy = 0.5 * (gAy + gBy)

        rv = rres[valid]
        rmed = float(np.median(rv))
        rres = rres - rmed
        scale_r = 1.4826 * float(np.median(np.abs(rv - rmed))) + 0.08
        c_rob = 3.2 if it < 2 else 2.6
        rob = 1.0 / (1.0 + (rres / (c_rob * scale_r)) ** 2)
        wt = w0 * valid.astype(float) * rob
        swt = wt.ravel()

        cols = []
        for k in range(p):
            cols.append((gx * phis[k]).ravel())
        for k in range(p):
            cols.append((gy * phis[k]).ravel())
        Jm = np.stack(cols, axis=1)

        H = Jm.T @ (Jm * swt[:, None])
        rhs = Jm.T @ (swt * rres.ravel())

        tr = max(float(np.trace(H)), 1e-9)
        pen = np.concatenate([pen0, pen0]) * tr + 1e-10
        H = H + np.diag(pen)

        try:
            delta = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(H, rhs, rcond=None)[0]

        dcu = -delta[:p]
        dcv = -delta[p:]
        if not (np.all(np.isfinite(dcu)) and np.all(np.isfinite(dcv))):
            break

        ddu = np.zeros_like(X)
        ddv = np.zeros_like(X)
        for k in range(p):
            ddu += dcu[k] * phis[k]
            ddv += dcv[k] * phis[k]
        maxmag = float(np.max(np.hypot(ddu, ddv)))
        if maxmag > 2.0:
            fac = 2.0 / maxmag
            dcu *= fac
            dcv *= fac
            maxmag = 2.0
        else:
            fac = 1.0

        cu[:p] += dcu
        cv[:p] += dcv

        if maxmag * fac < 0.0015:
            break

    fu, fv = _center_value(cu, cv, deg)
    if (not np.isfinite(fu)) or (not np.isfinite(fv)) or np.hypot(fu, fv) > 9.8:
        fu, fv = init_u, init_v
    elif np.hypot(fu - init_u, fv - init_v) > 8.0:
        fu, fv = init_u, init_v

    return float(fu), float(fv)
