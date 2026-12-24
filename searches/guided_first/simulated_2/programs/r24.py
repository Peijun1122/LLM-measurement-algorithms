import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view

_C = 63.5


def _p3(l, m, r):
    l = float(l); m = float(m); r = float(r)
    eps = 1e-7
    ll = np.log(max(l, eps)); lc = np.log(max(m, eps)); lr = np.log(max(r, eps))
    den = 2.0 * lc - ll - lr
    if l > eps and m > eps and r > eps and den > 1e-10:
        return float(np.clip(0.5 * (lr - ll) / den, -0.5, 0.5))
    d2 = l - 2.0 * m + r
    if d2 < -1e-10:
        return float(np.clip(0.5 * (l - r) / d2, -0.5, 0.5))
    return 0.0


def _sub_offsets(l, c, r, valid):
    l = np.asarray(l, float); c = np.asarray(c, float); r = np.asarray(r, float)
    eps = 1e-7
    ll = np.log(np.maximum(l, eps))
    lc = np.log(np.maximum(c, eps))
    lr = np.log(np.maximum(r, eps))
    den = 2.0 * lc - ll - lr
    ok = valid & (l > eps) & (c > eps) & (r > eps) & (den > 1e-9)
    off = np.where(ok, 0.5 * (lr - ll) / np.where(ok, den, 1.0), 0.0)
    d2 = l - 2.0 * c + r
    ok2 = (~ok) & valid & (d2 < -1e-9)
    off2 = np.where(ok2, 0.5 * (l - r) / np.where(ok2, d2, -1.0), 0.0)
    return np.clip(np.where(ok, off, off2), -0.5, 0.5)


def _global_shift(a, b):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    r2 = (X - _C) ** 2 + (Y - _C) ** 2
    w = np.exp(-r2 / (2.0 * 18.0 ** 2))
    aa = a * w; bb = b * w
    aa -= aa.mean(); bb -= bb.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    c0 = n // 2; R = 10
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    j, i = np.unravel_index(int(np.argmax(S)), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    py = c0 - R + j; px = c0 - R + i
    sx = _p3(C[py, px - 1], C[py, px], C[py, px + 1])
    sy = _p3(C[py - 1, px], C[py, px], C[py + 1, px])
    return float(px - c0 + sx), float(py - c0 + sy)


def _corr_patch(A, C, cy, cx, half, search):
    n = A.shape[0]
    lim = half + search
    cy = int(np.clip(cy, lim, n - 1 - lim))
    cx = int(np.clip(cx, lim, n - 1 - lim))
    w = 2 * half + 1
    side = 2 * search + 1
    P = A[cy - half:cy + half + 1, cx - half:cx + half + 1]
    P = P - P.mean()
    pn = float(np.sqrt(np.sum(P * P))) + 1e-12
    y0 = cy - half - search
    x0 = cx - half - search
    R = C[y0:y0 + w + 2 * search, x0:x0 + w + 2 * search]
    V = sliding_window_view(R, (w, w)).reshape(-1, w * w)
    V = V - V.mean(axis=1, keepdims=True)
    vn = np.sqrt(np.einsum('ij,ij->i', V, V)) + 1e-12
    S = ((V @ P.ravel()) / (pn * vn)).reshape(side, side)
    j, i = np.unravel_index(int(np.argmax(S)), S.shape)
    q = float(S[j, i])
    edge = (i == 0) or (i == side - 1) or (j == 0) or (j == side - 1)
    if edge:
        sx = 0.0; sy = 0.0
    else:
        sx = _p3(S[j, i - 1], q, S[j, i + 1])
        sy = _p3(S[j - 1, i], q, S[j + 1, i])
    return float(i - search + sx), float(j - search + sy), q, edge


def _node_field(A, C, nodes, half, search):
    m = len(nodes)
    du = np.zeros((m, m)); dv = np.zeros((m, m))
    qs = np.zeros((m, m)); ed = np.zeros((m, m), bool)
    for j, cyf in enumerate(nodes):
        cy = int(round(float(cyf)))
        for i, cxf in enumerate(nodes):
            cx = int(round(float(cxf)))
            uu, vv, qq, ee = _corr_patch(A, C, cy, cx, half, search)
            du[j, i] = uu; dv[j, i] = vv
            qs[j, i] = qq; ed[j, i] = ee
    return du, dv, qs, ed


def _fuse_nodes(vals, weights, nodes, sig, lam, prior, Y, X):
    sw = nd.gaussian_filter(weights, sig, mode='nearest')
    sv = nd.gaussian_filter(weights * vals, sig, mode='nearest')
    out = (sv + lam * prior) / (sw + lam)
    frac = sw / (sw + lam)
    n0 = float(nodes[0])
    step = float(nodes[1] - nodes[0])
    iy = (Y - n0) / step
    ix = (X - n0) / step
    field = nd.map_coordinates(out, [iy, ix], order=1, mode='nearest')
    conf = nd.map_coordinates(frac, [iy, ix], order=1, mode='nearest')
    return field, conf


def _dense_fields(a, C, search, ksize, covariance=False):
    n = a.shape[0]; N = n * n
    side = 2 * search + 1
    Cp = np.pad(C, search, mode='constant')

    if covariance:
        ma = nd.uniform_filter(a, size=ksize, mode='nearest')
        aa2 = nd.uniform_filter(a * a, size=ksize, mode='nearest')
        va = aa2 - ma * ma
        floor = 0.012 * float(np.mean(np.maximum(va, 0.0))) + 1e-12
        vaf = np.maximum(va, floor)
        V = np.empty((side * side, N), dtype=float)
        for jy in range(side):
            dy = jy - search
            s0 = search + dy
            for ix in range(side):
                dx = ix - search
                S = Cp[s0:s0 + n, search + dx:search + dx + n]
                ms = nd.uniform_filter(S, size=ksize, mode='nearest')
                ss2 = nd.uniform_filter(S * S, size=ksize, mode='nearest')
                cov = nd.uniform_filter(a * S, size=ksize, mode='nearest') - ma * ms
                vs = np.maximum(ss2 - ms * ms, floor)
                V[jy * side + ix] = (
                    cov / np.sqrt(vaf * vs + 1e-18)
                ).ravel()
    else:
        aa2 = nd.uniform_filter(a * a, size=ksize, mode='nearest')
        floor = 0.015 * float(np.mean(aa2)) + 1e-12
        aaf = np.maximum(aa2, floor)
        V = np.empty((side * side, N), dtype=float)
        for jy in range(side):
            dy = jy - search
            s0 = search + dy
            for ix in range(side):
                dx = ix - search
                S = Cp[s0:s0 + n, search + dx:search + dx + n]
                ss2 = nd.uniform_filter(S * S, size=ksize, mode='nearest')
                cr = nd.uniform_filter(a * S, size=ksize, mode='nearest')
                V[jy * side + ix] = (
                    cr / np.sqrt(aaf * np.maximum(ss2, floor) + 1e-18)
                ).ravel()

    cols = np.arange(N)
    best = np.argmax(V, axis=0)
    peak = V[best, cols]
    jy = best // side
    ix = best - jy * side

    vl = ix > 0; vr = ix < side - 1
    vu = jy > 0; vd = jy < side - 1
    il = V[np.where(vl, best - 1, best), cols]
    ir = V[np.where(vr, best + 1, best), cols]
    iu = V[np.where(vu, best - side, best), cols]
    idn = V[np.where(vd, best + side, best), cols]

    sx = _sub_offsets(il, peak, ir, vl & vr)
    sy = _sub_offsets(iu, peak, idn, vu & vd)
    sx = np.where(vl & vr, sx, 0.0)
    sy = np.where(vu & vd, sy, 0.0)

    du = (ix - search + sx).reshape(n, n)
    dv = (jy - search + sy).reshape(n, n)
    q = np.clip(peak, 0.0, 1.0).reshape(n, n)
    edge = ((ix == 0) | (ix == side - 1) |
            (jy == 0) | (jy == side - 1)).reshape(n, n)
    return du, dv, q, edge


def _count_peaks(img):
    s = nd.gaussian_filter(img, 0.6, mode='nearest')
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med))) * 1.4826
    if not np.isfinite(mad) or mad < 1e-10:
        return 0
    mx = nd.maximum_filter(s, size=3, mode='nearest')
    mask = (s == mx) & (s > med + 2.90 * mad)
    mask[:3, :] = False; mask[-3:, :] = False
    mask[:, :3] = False; mask[:, -3:] = False
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return 0
    rr = (ys - _C) ** 2 + (xs - _C) ** 2
    return int(np.sum(rr <= 44.0 * 44.0))


def _detect_particles(img):
    s = nd.gaussian_filter(img, 0.65, mode='nearest')
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med))) * 1.4826
    if not np.isfinite(mad) or mad < 1e-10:
        return np.empty(0), np.empty(0), np.empty(0)
    thr = med + 2.95 * mad
    mx = nd.maximum_filter(s, size=3, mode='nearest')
    mask = (s == mx) & (s > thr)
    mask[:3, :] = False; mask[-3:, :] = False
    mask[:, :3] = False; mask[:, -3:] = False
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.empty(0), np.empty(0), np.empty(0)
    c = s[ys, xs]
    l = s[ys, xs - 1]; r = s[ys, xs + 1]
    u = s[ys - 1, xs]; d = s[ys + 1, xs]
    one = np.ones(ys.shape, bool)
    sx = _sub_offsets(l, c, r, one)
    sy = _sub_offsets(u, c, d, one)
    q = (c - med) / mad
    good = np.isfinite(sx) & np.isfinite(sy) & (q > 2.8)
    return (xs[good] + sx[good], ys[good] + sy[good], q[good])


def _piecewise_shear(mx, my, dx, dy, qmin):
    """Detect a clean two-velocity shear layer and integrate it over 10x10."""
    n = mx.size
    if n < 28:
        return None
    if float(np.median(qmin)) < 3.60:
        return None

    wq = np.clip((qmin - 1.0) / 5.0, 0.20, 3.0) ** 2
    D = np.stack([dx, dy], axis=1)
    med = np.median(D, axis=0)
    Dc = D - med
    sw_all = float(wq.sum()) + 1e-12
    C = (Dc * wq[:, None]).T @ Dc / sw_all
    try:
        ev, evec = np.linalg.eigh(C)
    except np.linalg.LinAlgError:
        return None
    v = evec[:, int(np.argmax(ev))]
    p = Dc @ v

    lo, hi = np.percentile(p, [10.0, 90.0])
    if hi - lo < 0.25:
        return None
    c0 = float(lo); c1 = float(hi)
    lab = np.zeros(n, bool)
    for _ in range(12):
        mid = 0.5 * (c0 + c1)
        lab = p > mid
        if int(lab.sum()) < 5 or int((~lab).sum()) < 5:
            return None
        n0 = float(np.average(p[~lab], weights=wq[~lab]))
        n1 = float(np.average(p[lab], weights=wq[lab]))
        if n1 < n0:
            n0, n1 = n1, n0
            lab = ~lab
        if abs(n0 - c0) + abs(n1 - c1) < 1e-5:
            c0, c1 = n0, n1
            break
        c0, c1 = n0, n1

    if int(lab.sum()) < 8 or int((~lab).sum()) < 8:
        return None
    sep = float(c1 - c0)
    if sep < 1.20:
        return None

    w0 = wq[~lab]; w1 = wq[lab]
    p0 = p[~lab]; p1 = p[lab]
    s0 = float(w0.sum()) + 1e-12; s1 = float(w1.sum()) + 1e-12
    v0 = float(np.sum(w0 * (p0 - c0) ** 2) / s0)
    v1 = float(np.sum(w1 * (p1 - c1) ** 2) / s1)
    within = float(np.sqrt(max((s0 * v0 + s1 * v1) / (s0 + s1), 1e-12)))
    if sep / (within + 1e-6) < 4.20:
        return None

    mid = 0.5 * (c0 + c1)
    band = np.abs(p - mid) < 0.20 * sep
    if float(np.mean(band)) > 0.22:
        return None

    mu_d0 = np.average(D[~lab], axis=0, weights=w0)
    mu_d1 = np.average(D[lab], axis=0, weights=w1)

    P = np.stack([mx - _C, my - _C], axis=1)
    P0 = P[~lab]; P1 = P[lab]
    mp0 = np.average(P0, axis=0, weights=w0)
    mp1 = np.average(P1, axis=0, weights=w1)
    X0 = P0 - mp0; X1 = P1 - mp1
    Sw = (X0.T @ (w0[:, None] * X0) + X1.T @ (w1[:, None] * X1)) / (s0 + s1)
    Sw = Sw + np.eye(2) * 1e-4
    try:
        wn = np.linalg.solve(Sw, mp1 - mp0)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(wn)) or float(np.hypot(wn[0], wn[1])) < 1e-9:
        return None
    thr = float(wn @ (0.5 * (mp0 + mp1)))
    pred = (P @ wn) > thr
    if float(np.mean(pred == lab)) < 0.89:
        return None

    g = np.arange(10, dtype=float) - 4.5
    XX, YY = np.meshgrid(g, g)
    side = (XX * wn[0] + YY * wn[1]) > thr
    frac = float(np.mean(side))
    out = (1.0 - frac) * mu_d0 + frac * mu_d1
    if not np.all(np.isfinite(out)):
        return None
    return float(out[0]), float(out[1])


def _particle_correction(a, b, U, V):
    ax, ay, qa = _detect_particles(a)
    bx, by, qb = _detect_particles(b)
    if ax.size < 10 or bx.size < 10:
        return 0.0, 0.0

    ra2 = (ax - _C) ** 2 + (ay - _C) ** 2
    sel = ra2 <= 24.0 ** 2
    if int(np.sum(sel)) < 8:
        return 0.0, 0.0
    axs = ax[sel]; ays = ay[sel]; qas = qa[sel]
    Up = nd.map_coordinates(U, [ays, axs], order=1, mode='nearest')
    Vp = nd.map_coordinates(V, [ays, axs], order=1, mode='nearest')
    px = axs + Up; py = ays + Vp

    dxm = bx[None, :] - px[:, None]
    dym = by[None, :] - py[:, None]
    d2 = dxm * dxm + dym * dym
    near = np.argmin(d2, axis=1)
    best_a_for_b = np.argmin(d2, axis=0)
    ai = np.arange(axs.size)
    dmin = d2[ai, near]
    gate2 = 0.50 ** 2
    good = (dmin < gate2) & (best_a_for_b[near] == ai)
    ng = int(np.sum(good))
    if ng < 8:
        return 0.0, 0.0

    ia = ai[good]; ib = near[good]
    qmin0 = np.minimum(qas[ia], qb[ib])
    rx = bx[ib] - px[ia]
    ry = by[ib] - py[ia]
    mx = axs[ia]; my = ays[ia]

    mrx = float(np.median(rx)); mry = float(np.median(ry))
    dev = np.sqrt((rx - mrx) ** 2 + (ry - mry) ** 2)
    md = float(np.median(dev)) * 1.4826
    cut = max(0.16, 3.7 * md)
    keep = dev < cut
    if int(np.sum(keep)) < 7:
        return 0.0, 0.0

    rx = rx[keep]; ry = ry[keep]; mx = mx[keep]; my = my[keep]
    ia_k = ia[keep]; ib_k = ib[keep]
    qmin = qmin0[keep]
    dx_abs = bx[ib_k] - axs[ia_k]
    dy_abs = by[ib_k] - ays[ia_k]

    k0 = 59
    Uc = float(np.mean(U[k0:k0 + 10, k0:k0 + 10]))
    Vc = float(np.mean(V[k0:k0 + 10, k0:k0 + 10]))

    # Strong evidence of a sharp two-stream shear: integrate the two-mode
    # spatial partition directly over the central 10x10 pixel centres.
    piece = _piecewise_shear(mx, my, dx_abs, dy_abs, qmin)
    if piece is not None:
        pu, pv = piece
        if abs(pu - Uc) < 8.5 and abs(pv - Vc) < 8.5:
            alpha = 0.80
            return float(alpha * (pu - Uc)), float(alpha * (pv - Vc))

    # Otherwise retain the guarded robust quadratic residual correction.
    if ng < 10:
        return 0.0, 0.0
    if float(np.median(qmin0)) < 3.45:
        return 0.0, 0.0
    if int(rx.size) < 9 or float(np.median(qmin)) < 3.55:
        return 0.0, 0.0

    rr = (mx - _C) ** 2 + (my - _C) ** 2
    wbase = np.exp(-rr / (2.0 * 10.0 ** 2))
    wq = np.clip((qmin - 1.0) / 5.0, 0.25, 3.0) ** 2
    wbase = wbase * wq + 1e-9

    x = (mx - _C) / 10.0
    y = (my - _C) / 10.0
    X = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)
    R = np.stack([rx, ry], axis=1)

    w = wbase.copy()
    sol = np.zeros((6, 2), float)
    sc = 0.10
    for _ in range(5):
        H = X.T @ (X * w[:, None])
        H += np.eye(6) * (1e-6 * float(np.trace(H)) / 6.0 + 1e-12)
        try:
            sol = np.linalg.solve(H, X.T @ (w[:, None] * R))
        except np.linalg.LinAlgError:
            return 0.0, 0.0
        if not np.all(np.isfinite(sol)):
            return 0.0, 0.0
        e = R - X @ sol
        enorm = np.sqrt(e[:, 0] ** 2 + e[:, 1] ** 2)
        sc = 1.4826 * float(np.median(enorm))
        sc = float(np.clip(sc, 0.015, 0.18))
        rob = 1.0 / (1.0 + (enorm / (2.4 * sc)) ** 2)
        w = wbase * rob

    sw = float(np.sum(w))
    sw2 = float(np.sum(w * w)) + 1e-12
    neff = sw * sw / sw2
    if neff < 12.0 or sc > 0.135:
        return 0.0, 0.0

    H = X.T @ (X * w[:, None])
    H += np.eye(6) * (1e-6 * float(np.trace(H)) / 6.0 + 1e-12)
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return 0.0, 0.0
    e = R - X @ sol
    sigx = float(np.sqrt(np.sum(w * e[:, 0] ** 2) / (sw + 1e-12)))
    sigy = float(np.sqrt(np.sum(w * e[:, 1] ** 2) / (sw + 1e-12)))
    avec = np.array([1.0, 0.0, 0.0, 0.0825, 0.0, 0.0825])
    varscale = max(float(avec @ Hinv @ avec), 0.0)
    sex = 1.5 * sigx * np.sqrt(varscale)
    sey = 1.5 * sigy * np.sqrt(varscale)

    cx = float(sol[0, 0] + 0.0825 * (sol[3, 0] + sol[5, 0]))
    cy = float(sol[0, 1] + 0.0825 * (sol[3, 1] + sol[5, 1]))

    def _shrink(c, se):
        if not np.isfinite(c) or not np.isfinite(se) or se < 0:
            return 0.0
        if abs(c) <= 1.30 * se:
            return 0.0
        se = max(se, 1e-6)
        c = c * (1.0 - (se / c) ** 2)
        return float(np.clip(c, -0.30, 0.30))

    return _shrink(cx, sex), _shrink(cy, sey)


def estimate(A, B, G):
    A = np.asarray(A, float); B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    a = A - G
    b = B - G
    a -= nd.gaussian_filter(a, 6.0, mode='nearest')
    b -= nd.gaussian_filter(b, 6.0, mode='nearest')
    a -= float(np.median(a)); b -= float(np.median(b))
    a = nd.gaussian_filter(a, 0.45, mode='nearest')
    b = nd.gaussian_filter(b, 0.45, mode='nearest')

    sc0 = float(np.sqrt(0.5 * (np.mean(a * a) + np.mean(b * b))))
    if not np.isfinite(sc0) or sc0 < 1e-10:
        return 0.0, 0.0
    a /= sc0; b /= sc0

    npk = 0.5 * (_count_peaks(a) + _count_peaks(b))
    dense = npk >= 300.0
    very_dense = npk >= 500.0

    if npk < 110.0:
        kc, km, kf = 23, 19, 17
    elif npk < 300.0:
        kc, km, kf = 19, 15, 11
    elif not very_dense:
        kc, km, kf = 15, 11, 9
    else:
        kc, km, kf = 13, 9, 7

    Y, X = np.mgrid[:n, :n].astype(float)
    u0, v0 = _global_shift(a, b)

    nw = np.linspace(24.0, 104.0, 5)
    wdu, wdv, wq, _ = _node_field(a, b, nw, 14, 8)
    wwq = np.maximum(wq - 0.04, 0.0) ** 2
    U, Cw = _fuse_nodes(wdu, wwq, nw, 0.45, 0.08, u0, Y, X)
    V, _ = _fuse_nodes(wdv, wwq, nw, 0.45, 0.08, v0, Y, X)

    if dense:
        nf = np.linspace(18.0, 108.0, 7)
        fdu, fdv, fq, fed = _node_field(a, b, nf, 9, 8)
        fwq = np.maximum(fq - 0.10, 0.0) ** 2
        fwq = np.where(fed, 0.20 * fwq, fwq)
        Uf, Cf = _fuse_nodes(fdu, fwq, nf, 0.50, 0.055, u0, Y, X)
        Vf, _ = _fuse_nodes(fdv, fwq, nf, 0.50, 0.055, v0, Y, X)
        wf = Cf * Cf
        ww = Cw * Cw + 1e-8
        den = wf + ww + 1e-12
        U = np.clip((wf * Uf + ww * U) / den, -10.5, 10.5)
        V = np.clip((wf * Vf + ww * V) / den, -10.5, 10.5)
    else:
        U = np.clip(U, -10.5, 10.5)
        V = np.clip(V, -10.5, 10.5)

    bcoef = nd.spline_filter(b, order=3, mode='nearest')

    r0, r1 = 20, 108
    a_r = a[r0:r1, r0:r1]
    Yr = Y[r0:r1, r0:r1]
    Xr = X[r0:r1, r0:r1]
    border = 10

    if dense:
        use_cov = True
        if very_dense:
            stages = ((4, kc, 5.8), (2, km, 4.4), (1, km, 3.5),
                      (1, kf, 2.6), (1, kf, 1.8), (1, 5, 1.5))
        else:
            stages = ((4, kc, 5.8), (2, km, 4.4), (1, km, 3.5),
                      (1, kf, 2.6), (1, kf, 2.1))
    else:
        use_cov = False
        stages = ((4, kc, 7.0), (2, km, 5.0), (1, km, 4.0),
                  (1, kf, 2.8), (1, kf, 2.4))

    for search, ksize, sig in stages:
        Cr = nd.map_coordinates(
            bcoef,
            [Yr + V[r0:r1, r0:r1], Xr + U[r0:r1, r0:r1]],
            order=3, mode='nearest', prefilter=False
        )
        du, dv, q, edge = _dense_fields(a_r, Cr, search, ksize, covariance=use_cov)

        ww2 = np.maximum(q - 0.10, 0.0)
        ww2 = ww2 * ww2
        ww2 = np.where(edge, 0.25 * ww2, ww2)
        ww2[:border, :] = 0.0; ww2[-border:, :] = 0.0
        ww2[:, :border] = 0.0; ww2[:, -border:] = 0.0

        core = ww2[border:-border, border:-border]
        lam = 0.004 + 0.010 * float(np.mean(core))
        sw = nd.gaussian_filter(ww2, sig, mode='nearest')
        su = nd.gaussian_filter(ww2 * du, sig, mode='nearest')
        sv = nd.gaussian_filter(ww2 * dv, sig, mode='nearest')

        lim = float(search) + 0.7
        du_s = np.clip(su / (sw + lam), -lim, lim)
        dv_s = np.clip(sv / (sw + lam), -lim, lim)

        U[r0:r1, r0:r1] = np.clip(U[r0:r1, r0:r1] + du_s, -10.5, 10.5)
        V[r0:r1, r0:r1] = np.clip(V[r0:r1, r0:r1] + dv_s, -10.5, 10.5)

    k0 = (n - 10) // 2
    um = float(np.mean(U[k0:k0 + 10, k0:k0 + 10]))
    vm = float(np.mean(V[k0:k0 + 10, k0:k0 + 10]))

    try:
        cu, cv = _particle_correction(a, b, U, V)
    except Exception:
        cu, cv = 0.0, 0.0
    um += cu
    vm += cv

    return float(np.clip(um, -9.5, 9.5)), float(np.clip(vm, -9.5, 9.5))
