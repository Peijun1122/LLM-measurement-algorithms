import numpy as np
from scipy import ndimage as nd

_C = 63.5
_YY, _XX = np.mgrid[:128, :128].astype(float)
_R2 = (_XX - _C) ** 2 + (_YY - _C) ** 2
_W128 = np.outer(np.hanning(128), np.hanning(128))
_W32 = np.outer(np.hanning(32), np.hanning(32))
_OFFS = (-24, -12, 0, 12, 24)


def _p3(l, m, r):
    if l > 0.0 and m > 0.0 and r > 0.0:
        L = np.log(l)
        M = np.log(m)
        R = np.log(r)
        d = L - 2.0 * M + R
        if d < -1e-12:
            return float(np.clip((L - R) / (2.0 * d), -0.75, 0.75))
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _prep(I, G):
    raw = np.asarray(I, float)
    g = np.asarray(G, float)
    eq = (raw == g)
    masked = float(eq.mean()) > 0.35
    x = raw - g
    x = x - float(np.median(x))
    bp = nd.gaussian_filter(x, 0.80) - nd.gaussian_filter(x, 2.60)
    return bp.astype(float), masked


def _corr(pa, pb, win, R):
    n = pa.shape[0]
    sa = float(win.sum()) + 1e-12
    ma = float((pa * win).sum()) / sa
    mb = float((pb * win).sum()) / sa
    aa = (pa - ma) * win
    bb = (pb - mb) * win
    ea = float((aa * aa).sum()) + 1e-12
    eb = float((bb * bb).sum()) + 1e-12
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    c0 = n // 2
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    gj = c0 - R + int(j)
    gi = c0 - R + int(i)
    dx = _p3(C[gj, gi - 1], C[gj, gi], C[gj, gi + 1])
    dy = _p3(C[gj - 1, gi], C[gj, gi], C[gj + 1, gi])
    u = float(gi - c0) + dx
    v = float(gj - c0) + dy
    q = float(S[j, i]) / (np.sqrt(ea * eb) + 1e-12)
    q = float(np.clip(q, 0.0, 1.0))
    edge = (j <= 1 or j >= 2 * R - 1 or i <= 1 or i >= 2 * R - 1)
    return u, v, q, edge


def _global(a, b):
    u, v, q, edge = _corr(a, b, _W128, 10)
    if edge:
        q *= 0.25
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5)), q


def _warp(bf, U, V):
    return nd.map_coordinates(
        bf, [_YY + V, _XX + U], order=3, prefilter=False, mode='nearest'
    )


def _fit_poly(M, us, vs, base):
    w = base.copy()
    lams = np.array([1e-6, 1e-4, 1e-4, 2.5e-2, 2.5e-2, 2.5e-2], float)
    prior = 0.03
    cu = np.zeros(6)
    cv = np.zeros(6)
    good = base > 1e-4
    for _ in range(4):
        H = M.T @ (M * w[:, None]) + np.diag(lams)
        H[0, 0] += prior
        bu = M.T @ (w * us)
        bv = M.T @ (w * vs)
        try:
            cu = np.linalg.solve(H, bu)
            cv = np.linalg.solve(H, bv)
        except np.linalg.LinAlgError:
            cu = np.linalg.lstsq(M * np.sqrt(w + 1e-12)[:, None],
                                 us * np.sqrt(w + 1e-12), rcond=None)[0]
            cv = np.linalg.lstsq(M * np.sqrt(w + 1e-12)[:, None],
                                 vs * np.sqrt(w + 1e-12), rcond=None)[0]
            break
        if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
            return np.zeros(6), np.zeros(6)
        if good.sum() < 4:
            break
        ru = us - M @ cu
        rv = vs - M @ cv
        r = np.hypot(ru, rv)
        sc = max(1.4826 * float(np.median(r[good])), 0.12)
        th = 2.5 * sc
        hub = np.minimum(1.0, th / (r + 1e-12))
        w = base * hub
        if float((w * base).sum()) < 1e-8:
            break
    return cu, cv


def _lk_step(a, bf, U, V):
    bw = _warp(bf, U, V)
    ay, ax = np.gradient(a)
    by, bx = np.gradient(bw)
    gx = bx
    gy = by
    r = bw - a
    w0 = np.exp(-_R2 / (2.0 * 7.0 ** 2))
    sc = np.sqrt(float((w0 * r * r).sum()) / (float(w0.sum()) + 1e-12)) + 1e-9
    rob = 1.0 / (1.0 + (r / (2.0 * sc)) ** 2)
    w = (w0 * rob).ravel()
    xr = (_XX - _C) / 10.0
    yr = (_YY - _C) / 10.0
    J = np.empty((128, 128, 6), float)
    J[..., 0] = gx
    J[..., 1] = gx * xr
    J[..., 2] = gx * yr
    J[..., 3] = gy
    J[..., 4] = gy * xr
    J[..., 5] = gy * yr
    Jf = J.reshape(-1, 6)
    H = Jf.T @ (Jf * w[:, None])
    g = Jf.T @ (w * r.ravel())
    tr = float(np.trace(H))
    if not np.isfinite(tr) or tr <= 1e-12:
        return np.zeros(6)
    reg = np.array([1e-6, 5e-4, 5e-4, 1e-6, 5e-4, 5e-4], float) * tr
    H += np.diag(reg)
    try:
        p = -np.linalg.solve(H, g)
    except np.linalg.LinAlgError:
        p = -np.linalg.lstsq(H, g, rcond=None)[0]
    if not np.all(np.isfinite(p)):
        return np.zeros(6)
    p[0] = np.clip(p[0], -1.5, 1.5)
    p[3] = np.clip(p[3], -1.5, 1.5)
    p[[1, 2, 4, 5]] = np.clip(p[[1, 2, 4, 5]], -0.35, 0.35)
    return p


def _raw(a, b):
    ug, vg, qg = _global(a, b)
    bf = nd.spline_filter(b, order=3, mode='nearest')
    b_g = _warp(bf, ug, vg)

    rows = []
    us = []
    vs = []
    qs = []
    for oy in _OFFS:
        for ox in _OFFS:
            sy = 48 + oy
            sx = 48 + ox
            pa = a[sy:sy + 32, sx:sx + 32]
            pb = b_g[sy:sy + 32, sx:sx + 32]
            du, dv, q, edge = _corr(pa, pb, _W32, 9)
            if edge:
                q *= 0.25
            if abs(du) > 8.0 or abs(dv) > 8.0:
                q *= 0.3
            x = ox / 24.0
            y = oy / 24.0
            rows.append((1.0, x, y, x * x, x * y, y * y))
            us.append(du)
            vs.append(dv)
            qs.append(q)

    M = np.asarray(rows, float)
    us = np.asarray(us, float)
    vs = np.asarray(vs, float)
    qs = np.asarray(qs, float)
    dist = np.asarray([(ox * ox + oy * oy) for oy in _OFFS for ox in _OFFS], float)
    base = np.maximum(qs, 0.015) * np.exp(-dist / (2.0 * 32.0 ** 2))

    good = qs > 0.08
    if int(good.sum()) < 5 or float(base.sum()) < 0.15:
        return ug, vg
    rmag = np.hypot(us[good], vs[good])
    if float(np.median(rmag)) < 0.35 and float(np.percentile(rmag, 75)) < 0.70:
        return ug, vg

    cu, cv = _fit_poly(M, us, vs, base)
    if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
        return ug, vg
    cu = cu.copy()
    cv = cv.copy()
    cu[0] += ug
    cv[0] += vg
    if abs(cu[0]) > 10.0 or abs(cv[0]) > 10.0:
        return ug, vg

    xn = (_XX - _C) / 24.0
    yn = (_YY - _C) / 24.0
    U = cu[0] + cu[1] * xn + cu[2] * yn + cu[3] * xn * xn + cu[4] * xn * yn + cu[5] * yn * yn
    V = cv[0] + cv[1] * xn + cv[2] * yn + cv[3] * xn * xn + cv[4] * xn * yn + cv[5] * yn * yn

    # Mean of the quadratic field over the central 10x10 target pixels.
    v10 = 8.25 / (24.0 * 24.0)
    meanU = cu[0] + (cu[3] + cu[5]) * v10
    meanV = cv[0] + (cv[3] + cv[5]) * v10

    xr = (_XX - _C) / 10.0
    yr = (_YY - _C) / 10.0
    p1 = _lk_step(a, bf, U, V)
    meanU += p1[0]
    meanV += p1[3]
    U = U + p1[0] + p1[1] * xr + p1[2] * yr
    V = V + p1[3] + p1[4] * xr + p1[5] * yr

    p2 = _lk_step(a, bf, U, V)
    meanU += p2[0]
    meanV += p2[3]

    if not (np.isfinite(meanU) and np.isfinite(meanV)):
        return ug, vg
    return float(np.clip(meanU, -9.5, 9.5)), float(np.clip(meanV, -9.5, 9.5))


def estimate(A, B, G):
    a, ma = _prep(A, G)
    b, mb = _prep(B, G)
    if ma or mb:
        u, v, q = _global(a, b)
        if not (np.isfinite(u) and np.isfinite(v)):
            return 0.0, 0.0
        return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))
    u1, v1 = _raw(a, b)
    u2, v2 = _raw(b, a)
    u = 0.5 * (u1 - u2)
    v = 0.5 * (v1 - v2)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))
