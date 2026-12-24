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


def _continuous_refine(spla, splb, yc, xc, r, w, sw, du, dv):
    # Symmetric midpoint sampling of A and B on the same fixed patch.
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
    Y = yc + yy
    X = xc + xx
    base = np.sqrt(sw)
    for it in range(6):
        yb = Y + 0.5 * dv
        xb = X + 0.5 * du
        ya = Y - 0.5 * dv
        xa = X - 0.5 * du
        Bw = nd.map_coordinates(splb, [yb, xb], order=3, mode='nearest', prefilter=False)
        Aw = nd.map_coordinates(spla, [ya, xa], order=3, mode='nearest', prefilter=False)

        gBy, gBx = np.gradient(Bw)
        gAy, gAx = np.gradient(Aw)
        gx = 0.5 * (gAx + gBx)
        gy = 0.5 * (gAy + gBy)

        # Project both residual and gradients orthogonal to a constant,
        # making the objective a symmetric normalized correlation.
        mr = float(np.sum(w * (Bw - Aw)) / sw)
        res = (Bw - Aw) - mr
        mgx = float(np.sum(w * gx) / sw)
        mgy = float(np.sum(w * gy) / sw)
        gx -= mgx
        gy -= mgy

        med = float(np.median(res))
        sc = 1.4826 * float(np.median(np.abs(res - med))) + 0.04
        rw = 1.0 / (1.0 + (res / (2.8 * sc)) ** 2)
        wt = w * rw
        swt = float(np.sum(wt)) + 1e-12

        hxx = float(np.sum(wt * gx * gx))
        hxy = float(np.sum(wt * gx * gy))
        hyy = float(np.sum(wt * gy * gy))
        bx = float(np.sum(wt * gx * res))
        by = float(np.sum(wt * gy * res))

        tr = hxx + hyy
        lam = 1e-4 * tr + 1e-6 * swt
        hxx += lam
        hyy += lam
        det = hxx * hyy - hxy * hxy
        if det <= 1e-15:
            break
        ddu = -(hyy * bx - hxy * by) / det
        ddv = -(-hxy * bx + hxx * by) / det
        mag = float(np.hypot(ddu, ddv))
        lim = 0.6
        if mag > lim:
            fac = lim / mag
            ddu *= fac
            ddv *= fac
            mag = lim
        du += ddu
        dv += ddv
        if mag < 0.002:
            break

    yb = Y + 0.5 * dv
    xb = X + 0.5 * du
    ya = Y - 0.5 * dv
    xa = X - 0.5 * du
    Bw = nd.map_coordinates(splb, [yb, xb], order=3, mode='nearest', prefilter=False)
    Aw = nd.map_coordinates(spla, [ya, xa], order=3, mode='nearest', prefilter=False)
    B0 = Bw - np.sum(w * Bw) / sw
    A0 = Aw - np.sum(w * Aw) / sw
    corr = float(np.sum(w * A0 * B0) / (np.sqrt(np.sum(w * A0 * A0) * np.sum(w * B0 * B0)) + 1e-12))
    return float(du), float(dv), corr


def _fit_component(D, z, base, deg):
    w = base.copy()
    coef = np.zeros(D.shape[1], float)
    for _ in range(4):
        H = D.T @ (D * w[:, None])
        tr = max(float(np.trace(H)), 1e-9)
        if deg == 2:
            reg = np.zeros(D.shape[1])
            reg[3:] = 0.020 * tr
            H = H + np.diag(reg + 1e-7 * tr)
        elif deg == 1:
            H = H + np.eye(D.shape[1]) * (1e-6 * tr)
        else:
            H = H + np.eye(1) * 1e-9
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
        w = base * rw
    return coef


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

    spla = nd.spline_filter(sa, order=3, mode='nearest')
    splb = nd.spline_filter(sb, order=3, mode='nearest')

    offs = [(0, 0),
            (-7, 0), (7, 0), (0, -7), (0, 7),
            (-13, 0), (13, 0), (0, -13), (0, 13),
            (-7, -7), (-7, 7), (7, -7), (7, 7),
            (-13, -13), (-13, 13), (13, -13), (13, 13)]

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

        if not (np.isfinite(dx) and np.isfinite(dy)):
            continue

        du, dv, corr = _continuous_refine(spla, splb, yc, xc, r, w, sw, dx, dy)
        if not (np.isfinite(du) and np.isfinite(dv)) or np.hypot(du, dv) > 9.3:
            continue
        if np.hypot(du - dx, dv - dy) > 2.5:
            du, dv = dx, dy
            corr = 0.18
        if corr < 0.10:
            continue

        px.append(xc - c0)
        py.append(yc - c0)
        pu.append(du)
        pv.append(dv)
        pw.append(max(conf, 1e-6) * max(corr, 0.0) ** 2)

    if len(px) < 3:
        return _fallback(sa, sb)

    xr = np.asarray(px, float)
    yr = np.asarray(py, float)
    zu = np.asarray(pu, float)
    zv = np.asarray(pv, float)
    base = np.asarray(pw, float)

    dist2 = xr * xr + yr * yr
    base *= np.exp(-dist2 / (2.0 * 11.5 ** 2))
    mx = float(base.max()) + 1e-15
    base = base / mx

    scale = 10.0
    X = xr / scale
    Y = yr / scale
    m = len(X)
    if m >= 9:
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
        m2 = 8.25 / (scale * scale)
        u0 = float(cu[0] + (cu[3] + cu[5]) * m2)
        v0 = float(cv[0] + (cv[3] + cv[5]) * m2)
    else:
        u0 = float(cu[0])
        v0 = float(cv[0])
    return u0, v0
