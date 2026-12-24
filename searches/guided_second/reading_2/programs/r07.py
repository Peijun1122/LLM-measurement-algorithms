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


SCALE = 12.0
C0 = 63.5


def _design(xr, yr, deg):
    X = xr / SCALE
    Y = yr / SCALE
    if deg == 2:
        return np.stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y], axis=1)
    if deg == 1:
        return np.stack([np.ones_like(X), X, Y], axis=1)
    return np.ones((len(X), 1), float)


def _fit_component(D, z, base, deg, reg2):
    w = np.maximum(base.copy(), 0.0)
    mx = float(w.max()) if w.size else 0.0
    if mx <= 0.0:
        w = np.ones_like(w)
    else:
        w /= mx
    p = D.shape[1]
    coef = np.zeros(p, float)
    for _ in range(4):
        H = D.T @ (D * w[:, None])
        tr = max(float(np.trace(H)), 1e-9)
        pen = np.zeros(p, float)
        pen[0] = 1e-7 * tr
        if deg >= 1:
            pen[1:3] = 1e-6 * tr
        if deg == 2:
            pen[3:] = reg2 * tr
        H = H + np.diag(pen + 1e-12)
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
        w = np.maximum((w / (1.0 + (res / (2.8 * sc)) ** 2)) * rw, 1e-9)
    return coef


def _fit_field(xr, yr, zu, zv, base, reg2=0.020):
    good = (base > 0.0) & np.isfinite(zu) & np.isfinite(zv)
    m = int(np.sum(good))
    if m == 0:
        return None
    x = xr[good]
    y = yr[good]
    u = zu[good]
    v = zv[good]
    w = base[good]
    if m >= 8:
        deg = 2
    elif m >= 3:
        deg = 1
    else:
        deg = 0
    D = _design(x, y, deg)
    cu = _fit_component(D, u, w, deg, reg2)
    cv = _fit_component(D, v, w, deg, reg2)
    return cu, cv, deg


def _eval_field(cu, cv, deg, xr, yr):
    X = xr / SCALE
    Y = yr / SCALE
    if deg == 2:
        u = cu[0] + cu[1] * X + cu[2] * Y + cu[3] * X * X + cu[4] * X * Y + cu[5] * Y * Y
        v = cv[0] + cv[1] * X + cv[2] * Y + cv[3] * X * X + cv[4] * X * Y + cv[5] * Y * Y
    elif deg == 1:
        u = cu[0] + cu[1] * X + cu[2] * Y
        v = cv[0] + cv[1] * X + cv[2] * Y
    else:
        u = np.full_like(X, cu[0])
        v = np.full_like(X, cv[0])
    return u, v


def _warp_pair(sa, sb, spla, splb, cu, cv, deg, Y, X):
    xr = X - C0
    yr = Y - C0
    U, V = _eval_field(cu, cv, deg, xr, yr)
    Ya = Y - 0.5 * V
    Xa = X - 0.5 * U
    Yb = Y + 0.5 * V
    Xb = X + 0.5 * U
    A_w = nd.map_coordinates(spla, [Ya, Xa], order=3, mode='nearest', prefilter=False)
    B_w = nd.map_coordinates(splb, [Yb, Xb], order=3, mode='nearest', prefilter=False)
    return A_w, B_w


def _make_weights(r):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
    rho = np.hypot(xx, yy)
    sig = 0.45 * r
    w = np.exp(-(xx * xx + yy * yy) / (2.0 * sig * sig))
    taper = 0.5 * (1.0 + np.cos(np.pi * np.clip((rho - (r - 2.0)) / 2.0, 0.0, 1.0)))
    w *= taper
    return w, float(w.sum()) + 1e-12


def estimate(A, B, G):
    sa, sb = _prep(A, B, G)
    n = sa.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)

    offs = [(0, 0),
            (0, -6), (0, 6), (-6, 0), (6, 0),
            (0, -12), (0, 12), (-12, 0), (12, 0),
            (-6, -6), (-6, 6), (6, -6), (6, 6)]
    m = len(offs)
    ycs = np.array([64 + oy for oy, ox in offs], int)
    xcs = np.array([64 + ox for oy, ox in offs], int)
    yr_nodes = np.array([yc - C0 for yc in ycs], float)
    xr_nodes = np.array([xc - C0 for xc in xcs], float)

    w9, sw9 = _make_weights(9)
    w8, sw8 = _make_weights(8)
    w7, sw7 = _make_weights(7)

    # Pass 1: zero initial field, larger window and full search.
    gu = np.zeros(m)
    gv = np.zeros(m)
    gc = np.zeros(m)
    for k in range(m):
        res = _sym_match(sa, sb, ycs[k], xcs[k], 9, 9, w9, sw9)
        if res is not None:
            gu[k], gv[k], gc[k] = res
    fit1 = _fit_field(xr_nodes, yr_nodes, gu, gv, gc, reg2=0.020)
    if fit1 is None:
        return _fallback(sa, sb)
    cu, cv, deg = fit1

    spla = nd.spline_filter(sa, order=3, mode='nearest')
    splb = nd.spline_filter(sb, order=3, mode='nearest')

    # Helper to prepare next warp and consistent node baseline.
    node_u, node_v = _eval_field(cu, cv, deg, xr_nodes, yr_nodes)

    # Pass 2: midpoint warp using quadratic field, smaller window, residual search.
    Aw, Bw = _warp_pair(sa, sb, spla, splb, cu, cv, deg, Y, X)
    gu2 = node_u.copy()
    gv2 = node_v.copy()
    gc2 = np.zeros(m)
    for k in range(m):
        res = _sym_match(Aw, Bw, ycs[k], xcs[k], 8, 5, w8, sw8)
        if res is not None:
            gu2[k] = node_u[k] + res[0]
            gv2[k] = node_v[k] + res[1]
            gc2[k] = res[2]
    fit2 = _fit_field(xr_nodes, yr_nodes, gu2, gv2, gc2, reg2=0.016)
    if fit2 is None:
        fit2 = (cu, cv, deg)
    cu2, cv2, deg2 = fit2
    node_u2, node_v2 = _eval_field(cu2, cv2, deg2, xr_nodes, yr_nodes)

    # Pass 3: second deformation, small window, tight residual search.
    Aw, Bw = _warp_pair(sa, sb, spla, splb, cu2, cv2, deg2, Y, X)
    gu3 = node_u2.copy()
    gv3 = node_v2.copy()
    gc3 = np.zeros(m)
    for k in range(m):
        res = _sym_match(Aw, Bw, ycs[k], xcs[k], 7, 3, w7, sw7)
        if res is not None:
            gu3[k] = node_u2[k] + res[0]
            gv3[k] = node_v2[k] + res[1]
            gc3[k] = res[2]

    # Final robust fit, weighted toward the centre and averaged over the central 10x10.
    dist2 = xr_nodes * xr_nodes + yr_nodes * yr_nodes
    base = gc3 * np.exp(-dist2 / (2.0 * 9.5 ** 2))
    fit3 = _fit_field(xr_nodes, yr_nodes, gu3, gv3, base, reg2=0.012)
    if fit3 is None:
        cu3, cv3, deg3 = cu2, cv2, deg2
    else:
        cu3, cv3, deg3 = fit3

    if deg3 == 2:
        m2 = 8.25 / (SCALE * SCALE)
        u0 = float(cu3[0] + (cu3[3] + cu3[5]) * m2)
        v0 = float(cv3[0] + (cv3[3] + cv3[5]) * m2)
    else:
        u0 = float(cu3[0])
        v0 = float(cv3[0])

    if not (np.isfinite(u0) and np.isfinite(v0)) or np.hypot(u0, v0) > 9.8:
        return _fallback(sa, sb)
    return u0, v0
