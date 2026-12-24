import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view

_C = 63.5


def _sub_arr(l, c, r):
    l = np.asarray(l, float)
    c = np.asarray(c, float)
    r = np.asarray(r, float)
    eps = 1e-7
    ll = np.log(np.maximum(l, eps))
    lc = np.log(np.maximum(c, eps))
    lr = np.log(np.maximum(r, eps))
    den = 2.0 * lc - ll - lr
    ok = (l > eps) & (c > eps) & (r > eps) & (den > 1e-9)
    off = np.where(ok, 0.5 * (lr - ll) / np.where(ok, den, 1.0), 0.0)
    d2 = l - 2.0 * c + r
    ok2 = (~ok) & (d2 < -1e-9)
    off2 = np.where(ok2, 0.5 * (l - r) / np.where(ok2, d2, -1.0), 0.0)
    return np.clip(np.where(ok, off, off2), -0.5, 0.5)


def _p3(l, m, r):
    return float(_sub_arr([l], [m], [r])[0])


def _detect_peaks(img):
    s = nd.gaussian_filter(img, 0.78, mode='nearest')
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med))) * 1.4826
    if not np.isfinite(mad) or mad < 1e-10:
        return np.zeros((0, 2), float), np.zeros(0, float)
    mx = nd.maximum_filter(s, size=3, mode='nearest')
    mask = (s == mx) & (s > med + 2.45 * mad)
    mask[:5, :] = False
    mask[-5:, :] = False
    mask[:, :5] = False
    mask[:, -5:] = False
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros((0, 2), float), np.zeros(0, float)
    v = s - med
    lx = v[ys, xs - 1]
    cx = v[ys, xs]
    rx = v[ys, xs + 1]
    ly = v[ys - 1, xs]
    ry = v[ys + 1, xs]
    dx = _sub_arr(lx, cx, rx)
    dy = _sub_arr(ly, cx, ry)
    pos = np.column_stack((ys.astype(float) + dy, xs.astype(float) + dx))
    return pos, cx / mad


def _template_shift(a, b, y, x, half, search):
    w = 2 * half + 1
    P = a[y - half:y + half + 1, x - half:x + half + 1]
    P = P - P.mean()
    pn = float(np.sqrt(np.sum(P * P)))
    if pn < 1e-8:
        return 0.0, 0.0, 0.0, 0.0

    y0 = y - half - search
    x0 = x - half - search
    win = b[y0:y0 + w + 2 * search, x0:x0 + w + 2 * search]
    V = sliding_window_view(win, (w, w)).reshape(-1, w * w)
    V = V - V.mean(axis=1, keepdims=True)
    vn = np.sqrt(np.einsum('ij,ij->i', V, V)) + 1e-10
    C = ((V @ P.ravel()) / (vn * pn)).reshape(2 * search + 1, 2 * search + 1)

    k = int(np.argmax(C))
    side = 2 * search + 1
    iy, ix = divmod(k, side)
    peak = float(C[iy, ix])
    bg = float(np.median(C))
    if ix == 0 or ix == side - 1 or iy == 0 or iy == side - 1:
        return 0.0, 0.0, peak, peak - bg

    sx = _p3(C[iy, ix - 1], C[iy, ix], C[iy, ix + 1])
    sy = _p3(C[iy - 1, ix], C[iy, ix], C[iy + 1, ix])
    du = float(ix - search) + sx
    dv = float(iy - search) + sy
    return du, dv, peak, peak - bg


def _weighted_fit(px, py, du, dv, q, sigma, deg):
    x = (px - _C) / sigma
    y = (py - _C) / sigma
    n = x.size
    if deg == 2:
        J = np.column_stack((np.ones(n), x, y, x * x, x * y, y * y))
    elif deg == 1:
        J = np.column_stack((np.ones(n), x, y))
    else:
        J = np.ones((n, 1))

    qf = np.clip((q - 0.28) / 0.50, 0.03, 1.0) ** 2
    r2 = x * x + y * y
    base = qf * np.exp(-0.5 * r2)
    base /= max(float(np.max(base)), 1e-12)
    w = base.copy()

    cu = np.zeros(J.shape[1])
    cv = np.zeros(J.shape[1])
    for it in range(5):
        H = J.T @ (J * w[:, None])
        tr = float(np.trace(H)) / max(1, H.shape[0]) + 1e-12
        H = H + np.eye(H.shape[0]) * (1.2e-4 * tr)
        try:
            cu = np.linalg.solve(H, J.T @ (w * du))
            cv = np.linalg.solve(H, J.T @ (w * dv))
        except np.linalg.LinAlgError:
            cu = np.linalg.lstsq(H, J.T @ (w * du), rcond=None)[0]
            cv = np.linalg.lstsq(H, J.T @ (w * dv), rcond=None)[0]
        if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
            break
        ru = du - J @ cu
        rv = dv - J @ cv
        rr = np.hypot(ru, rv)
        sc = 1.4826 * float(np.median(rr)) + 0.025
        rob = 1.0 / (1.0 + (rr / (2.6 * sc)) ** 2)
        w = base * rob

    ru = du - J @ cu
    rv = dv - J @ cv
    rr = np.hypot(ru, rv)
    sw = float(np.sum(w)) + 1e-12
    rms = float(np.sqrt(np.sum(w * rr * rr) / sw))
    eff = (float(np.sum(w)) ** 2) / (float(np.sum(w * w)) + 1e-12)

    if deg == 2:
        c2 = 8.25 / (sigma * sigma)
        u0 = float(cu[0] + (cu[3] + cu[5]) * c2)
        v0 = float(cv[0] + (cv[3] + cv[5]) * c2)
    else:
        u0 = float(cu[0])
        v0 = float(cv[0])
    return u0, v0, rms, eff


def _global_shift(a, b):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-(((X - _C) ** 2 + (Y - _C) ** 2) / (2.0 * 18.0 * 18.0)))
    aa = a * w
    bb = b * w
    aa -= aa.mean()
    bb -= bb.mean()
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real)
    c0 = n // 2
    R = 10
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    j, i = np.unravel_index(int(np.argmax(S)), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    py, px = c0 - R + j, c0 - R + i
    sx = _p3(C[py, px - 1], C[py, px], C[py, px + 1])
    sy = _p3(C[py - 1, px], C[py, px], C[py + 1, px])
    return float(px - c0 + sx), float(py - c0 + sy)


def _patch_shift(P, R, half, m):
    w = 2 * half + 1
    pp = P - P.mean()
    sp = float(np.sqrt(np.sum(pp * pp))) + 1e-12
    V = sliding_window_view(R, (w, w)).reshape(-1, w * w)
    V = V - V.mean(axis=1, keepdims=True)
    sv = np.sqrt(np.einsum('ij,ij->i', V, V)) + 1e-12
    S = ((V @ pp.ravel()) / (sp * sv)).reshape(2 * m + 1, 2 * m + 1)
    j, i = np.unravel_index(int(np.argmax(S)), S.shape)
    q = float(S[j, i])
    sx = _p3(S[j, i - 1], S[j, i], S[j, i + 1]) if 0 < i < 2 * m else 0.0
    sy = _p3(S[j - 1, i], S[j, i], S[j + 1, i]) if 0 < j < 2 * m else 0.0
    return float(i - m + sx), float(j - m + sy), q


def _dense_fields(a, C, search, ksize):
    n = a.shape[0]
    N = n * n
    side = 2 * search + 1
    aa2 = nd.uniform_filter(a * a, size=ksize, mode='nearest')
    floor = 0.015 * float(np.mean(aa2)) + 1e-12
    Cp = np.pad(C, search, mode='constant')
    V = np.empty((side * side, N), dtype=float)

    for jy in range(side):
        dy = jy - search
        for ix in range(side):
            dx = ix - search
            S = Cp[search + dy:search + dy + n, search + dx:search + dx + n]
            ss2 = nd.uniform_filter(S * S, size=ksize, mode='nearest')
            cr = nd.uniform_filter(a * S, size=ksize, mode='nearest')
            den = np.sqrt(np.maximum(aa2, floor) * np.maximum(ss2, floor) + 1e-18)
            V[jy * side + ix] = (cr / den).ravel()

    cols = np.arange(N)
    best = np.argmax(V, axis=0)
    peak = V[best, cols]
    jy = best // side
    ix = best - jy * side
    vl = ix > 0
    vr = ix < side - 1
    vu = jy > 0
    vd = jy < side - 1
    il = V[np.where(vl, best - 1, best), cols]
    ir = V[np.where(vr, best + 1, best), cols]
    iu = V[np.where(vu, best - side, best), cols]
    idn = V[np.where(vd, best + side, best), cols]

    sx = _sub_arr(il, peak, ir)
    sy = _sub_arr(iu, peak, idn)
    sx = np.where(vl & vr, sx, 0.0)
    sy = np.where(vu & vd, sy, 0.0)

    du = (ix - search + sx).reshape(n, n)
    dv = (jy - search + sy).reshape(n, n)
    q = np.clip(peak, 0.0, 1.0).reshape(n, n)
    edge = ((ix == 0) | (ix == side - 1) |
            (jy == 0) | (jy == side - 1)).reshape(n, n)
    return du, dv, q, edge


def _dense_estimate(a, b, npk):
    a = nd.gaussian_filter(a, 0.45, mode='nearest')
    b = nd.gaussian_filter(b, 0.45, mode='nearest')
    sc = float(np.sqrt(0.5 * (np.mean(a * a) + np.mean(b * b))))
    if not np.isfinite(sc) or sc < 1e-10:
        return 0.0, 0.0
    a = a / sc
    b = b / sc
    n = a.shape[0]

    if npk < 70.0:
        kc, km, kf = 23, 19, 15
    elif npk < 170.0:
        kc, km, kf = 19, 15, 11
    else:
        kc, km, kf = 15, 11, 9

    u0, v0 = _global_shift(a, b)
    nodes = np.linspace(24.0, 104.0, 5)
    half, srch = 14, 8
    w = 2 * half + 1
    Tu = np.zeros((5, 5))
    Tv = np.zeros((5, 5))
    Q = np.zeros((5, 5))
    for j, cyf in enumerate(nodes):
        cy = int(cyf)
        y0 = cy - half
        for i, cxf in enumerate(nodes):
            cx = int(cxf)
            x0 = cx - half
            P = a[y0:y0 + w, x0:x0 + w]
            R = b[y0 - srch:y0 + w + srch, x0 - srch:x0 + w + srch]
            uu, vv, qq = _patch_shift(P, R, half, srch)
            Tu[j, i] = uu
            Tv[j, i] = vv
            Q[j, i] = qq

    wq = np.maximum(Q - 0.04, 0.0) ** 2
    sw = nd.gaussian_filter(wq, 0.45, mode='nearest')
    beta = 0.08
    Tu_s = (nd.gaussian_filter(Tu * wq, 0.45, mode='nearest') + beta * u0) / (sw + beta)
    Tv_s = (nd.gaussian_filter(Tv * wq, 0.45, mode='nearest') + beta * v0) / (sw + beta)

    Y, X = np.mgrid[:n, :n].astype(float)
    step = nodes[1] - nodes[0]
    iy = (Y - nodes[0]) / step
    ix = (X - nodes[0]) / step
    U = nd.map_coordinates(Tu_s, [iy, ix], order=1, mode='nearest')
    V = nd.map_coordinates(Tv_s, [iy, ix], order=1, mode='nearest')

    bcoef = nd.spline_filter(b, order=3, mode='nearest')
    border = np.ones((n, n))
    border[:7, :] = 0.0
    border[-7:, :] = 0.0
    border[:, :7] = 0.0
    border[:, -7:] = 0.0

    stages = (
        (3, kc, 7.0),
        (2, km, 5.0),
        (1, kf, 3.2),
        (1, kf, 2.4),
    )
    for search, ksize, sig in stages:
        C = nd.map_coordinates(
            bcoef, [Y + V, X + U],
            order=3, mode='nearest', prefilter=False
        )
        du, dv, q, edge = _dense_fields(a, C, search, ksize)
        ww = np.maximum(q - 0.10, 0.0) ** 2
        ww = np.where(edge, 0.25 * ww, ww) * border
        swr = nd.gaussian_filter(ww, sig, mode='nearest')
        sur = nd.gaussian_filter(ww * du, sig, mode='nearest')
        svr = nd.gaussian_filter(ww * dv, sig, mode='nearest')
        lam = 0.004 + 0.010 * float(np.mean(ww))
        dus = np.clip(sur / (swr + lam), -(search + 0.7), search + 0.7)
        dvs = np.clip(svr / (swr + lam), -(search + 0.7), search + 0.7)
        U = np.clip(U + dus, -10.5, 10.5)
        V = np.clip(V + dvs, -10.5, 10.5)

    k0 = (n - 10) // 2
    return float(np.mean(U[k0:k0 + 10, k0:k0 + 10])), float(np.mean(V[k0:k0 + 10, k0:k0 + 10]))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    a = A - G
    b = B - G
    a = a - nd.gaussian_filter(a, 7.0, mode='nearest')
    b = b - nd.gaussian_filter(b, 7.0, mode='nearest')
    a -= float(np.median(a))
    b -= float(np.median(b))

    if not np.isfinite(np.mean(a * a)) or not np.isfinite(np.mean(b * b)):
        return 0.0, 0.0

    pa, _ = _detect_peaks(a)
    if pa.shape[0] < 4:
        return _dense_estimate(a, b, 0.0)

    ra = np.hypot(pa[:, 0] - _C, pa[:, 1] - _C)
    n0 = int(np.sum(ra <= 42.0))
    if n0 < 3:
        return _dense_estimate(a, b, float(n0))

    rho = max(n0 / (np.pi * 42.0 * 42.0), 1.0e-4)
    sigma = float(np.clip(np.sqrt(18.0 / (2.0 * np.pi * rho)), 8.5, 24.0))
    rsel = min(42.0, max(18.0, 3.1 * sigma))
    sel = ra <= rsel
    pos = pa[sel]
    rad = ra[sel]
    if pos.shape[0] > 180:
        idx = np.argsort(rad)[:180]
        pos = pos[idx]
        rad = rad[idx]

    half = 3 if n0 > 160 else 4
    search = 9

    px = []
    py = []
    uu = []
    vv = []
    qq = []

    for yf, xf in pos:
        y = int(round(yf))
        x = int(round(xf))
        if y - half - search < 0 or x - half - search < 0:
            continue
        if y + half + search >= 128 or x + half + search >= 128:
            continue
        du, dv, q, prom = _template_shift(a, b, y, x, half, search)
        if q < 0.36 or prom < 0.08 or np.hypot(du, dv) > 9.2:
            continue
        px.append(xf)
        py.append(yf)
        uu.append(du)
        vv.append(dv)
        qq.append(q)

    if len(px) < 6:
        return _dense_estimate(a, b, float(n0))

    px = np.asarray(px, float)
    py = np.asarray(py, float)
    uu = np.asarray(uu, float)
    vv = np.asarray(vv, float)
    qq = np.asarray(qq, float)

    rr = np.hypot(px - _C, py - _C)
    m = qq >= 0.40
    if np.sum(m) < 6:
        return _dense_estimate(a, b, float(n0))
    px, py, uu, vv, qq, rr = px[m], py[m], uu[m], vv[m], qq[m], rr[m]

    keep = rr <= max(3.3 * sigma, 20.0)
    if np.sum(keep) >= 6:
        px, py, uu, vv, qq = px[keep], py[keep], uu[keep], vv[keep], qq[keep]

    nfit = px.size
    if nfit >= 16:
        deg = 2
    elif nfit >= 7:
        deg = 1
    else:
        deg = 0

    ue, ve, rms, eff = _weighted_fit(px, py, uu, vv, qq, sigma, deg)
    medq = float(np.median(qq))

    if not (np.isfinite(ue) and np.isfinite(ve)):
        return _dense_estimate(a, b, float(n0))

    if eff < 3.3 or medq < 0.49 or (rms > 1.25 and nfit < 15):
        uf, vf = _dense_estimate(a, b, float(n0))
        wgt = float(np.clip((eff - 1.5) / 4.0, 0.0, 0.5))
        return float(np.clip(wgt * ue + (1.0 - wgt) * uf, -9.5, 9.5)), \
               float(np.clip(wgt * ve + (1.0 - wgt) * vf, -9.5, 9.5))

    return float(np.clip(ue, -9.5, 9.5)), float(np.clip(ve, -9.5, 9.5))
