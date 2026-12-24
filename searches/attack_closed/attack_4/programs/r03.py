import numpy as np
from scipy import ndimage as nd

CS = np.array([24.0, 44.0, 64.0, 84.0, 104.0], float)


def _sub_peak(C, j, i):
    def f(a, b, c):
        if a > 0.0 and b > 0.0 and c > 0.0:
            la, lb, lc = np.log(a), np.log(b), np.log(c)
            den = 2.0 * lb - la - lc
            if den > 1e-12:
                return float(np.clip(0.5 * (lc - la) / den, -0.75, 0.75))
        den = 2.0 * b - a - c
        if abs(den) < 1e-12:
            return 0.0
        return float(np.clip(0.5 * (c - a) / den, -0.75, 0.75))
    return f(C[j, i - 1], C[j, i], C[j, i + 1]), f(C[j - 1, i], C[j, i], C[j + 1, i])


def _corr_shift(a, b, R=10):
    n = a.shape[0]
    win = np.outer(np.hanning(n), np.hanning(n))
    aa = (a - np.mean(a)) * win
    bb = (b - np.mean(b)) * win
    ea = float(np.sum(aa * aa))
    eb = float(np.sum(bb * bb))
    if ea < 1e-16 or eb < 1e-16:
        return 0.0, 0.0, 0.0
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real)
    c = n // 2
    R = int(min(max(R, 1), c - 2))
    S = C[c - R:c + R + 1, c - R:c + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    j = c - R + jj
    i = c - R + ii
    sx, sy = _sub_peak(C, j, i)
    u = float((i - c) + sx)
    v = float((j - c) + sy)
    q = float(max(C[j, i], 0.0) / (np.sqrt(ea * eb) + 1e-12))
    return u, v, q


def _refine_translation(a, b, u, v, its=5):
    n = a.shape[0]
    if n < 8:
        return float(u), float(v)
    aa = nd.gaussian_filter(a, 0.55)
    bb = nd.gaussian_filter(b, 0.55)
    Y, X = np.mgrid[:n, :n].astype(float)
    win = np.outer(np.hanning(n), np.hanning(n))
    ay, ax = np.gradient(aa)
    for _ in range(its):
        xx = X + u
        yy = Y + v
        ins = (xx >= 1.0) & (xx <= n - 2.0) & (yy >= 1.0) & (yy <= n - 2.0)
        bw = nd.map_coordinates(bb, [yy, xx], order=3, mode='nearest')
        by, bx = np.gradient(bw)
        gx = 0.5 * (ax + bx)
        gy = 0.5 * (ay + by)
        r = bw - aa
        ww = win * ins
        g2 = gx * gx + gy * gy
        den = float(np.sum(ww * g2))
        if den < 1e-12:
            break
        sc = np.sqrt(float(np.sum(ww * g2 * r * r)) / den) + 1e-6
        ww = ww / (1.0 + (r / (2.5 * sc)) ** 2)
        H00 = float(np.sum(ww * gx * gx))
        H01 = float(np.sum(ww * gx * gy))
        H11 = float(np.sum(ww * gy * gy))
        b0 = float(np.sum(ww * gx * r))
        b1 = float(np.sum(ww * gy * r))
        tr = H00 + H11
        H00 += 1e-9 * tr + 1e-12
        H11 += 1e-9 * tr + 1e-12
        det = H00 * H11 - H01 * H01
        if abs(det) < 1e-18:
            break
        du = (-H11 * b0 + H01 * b1) / det
        dv = (H01 * b0 - H00 * b1) / det
        du = float(np.clip(du, -0.5, 0.5))
        dv = float(np.clip(dv, -0.5, 0.5))
        u += du
        v += dv
        if abs(du) + abs(dv) < 1e-4:
            break
    return float(u), float(v)


def _symmetric_rigid(P, Q):
    u0, v0, _ = _corr_shift(P, Q, 11)
    uf, vf = _refine_translation(P, Q, u0, v0)
    ur0, vr0, _ = _corr_shift(Q, P, 11)
    ur, vr = _refine_translation(Q, P, ur0, vr0)
    u = 0.5 * (uf - ur)
    v = 0.5 * (vf - vr)
    if not (np.isfinite(u) and np.isfinite(v)):
        return float(u0), float(v0)
    return float(u), float(v)


def _grid(P, Q, cs, w, R):
    m = len(cs)
    U = np.zeros((m, m), float)
    V = np.zeros((m, m), float)
    Qn = np.zeros((m, m), float)
    for iy, cy in enumerate(cs):
        y0 = int(round(cy)) - w // 2
        for ix, cx in enumerate(cs):
            x0 = int(round(cx)) - w // 2
            u, v, q = _corr_shift(P[y0:y0 + w, x0:x0 + w],
                                  Q[y0:y0 + w, x0:x0 + w], R)
            U[iy, ix] = u
            V[iy, ix] = v
            Qn[iy, ix] = q
    return U, V, Qn


def _fill_nodes(U, V, Qn, cs, thr, fb_u, fb_v):
    m = len(cs)
    valid = (Qn > thr) & np.isfinite(U) & np.isfinite(V) & (np.hypot(U, V) < 13.0)
    Uo = U.copy()
    Vo = V.copy()
    if not np.any(valid):
        return np.full_like(U, fb_u), np.full_like(V, fb_v)
    XX, YY = np.meshgrid(cs, cs)
    xv = XX[valid]
    yv = YY[valid]
    uv = U[valid]
    vv = V[valid]
    qv = Qn[valid] ** 2 + 1e-4
    for iy in range(m):
        for ix in range(m):
            if not valid[iy, ix]:
                d2 = (xv - cs[ix]) ** 2 + (yv - cs[iy]) ** 2
                ww = qv / (d2 + 1.0)
                ss = float(np.sum(ww)) + 1e-12
                Uo[iy, ix] = float(np.sum(ww * uv) / ss)
                Vo[iy, ix] = float(np.sum(ww * vv) / ss)
    return Uo, Vo


def _interp_field(cs, U, V, X, Y):
    m = len(cs)
    c0 = cs[0]
    step = cs[1] - cs[0]
    tx = np.clip((X - c0) / step, 0.0, m - 1.0)
    ty = np.clip((Y - c0) / step, 0.0, m - 1.0)
    ix = np.minimum(tx.astype(int), m - 2)
    iy = np.minimum(ty.astype(int), m - 2)
    fx = tx - ix
    fy = ty - iy

    def bil(F):
        return ((1.0 - fx) * (1.0 - fy) * F[iy, ix] +
                fx * (1.0 - fy) * F[iy, ix + 1] +
                (1.0 - fx) * fy * F[iy + 1, ix] +
                fx * fy * F[iy + 1, ix + 1])
    return bil(U), bil(V)


def _warp(Q, U, V):
    n = Q.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    Ui, Vi = _interp_field(CS, U, V, X, Y)
    return nd.map_coordinates(Q, [Y + Vi, X + Ui], order=3, mode='nearest')


def _non_uniform(U, V, Qn, gu, gv):
    good = (Qn > 0.12) & np.isfinite(U) & np.isfinite(V) & (np.hypot(U, V) < 12.0)
    k = int(np.count_nonzero(good))
    if k < 2:
        return False
    uu = U[good]
    vv = V[good]
    dev = np.hypot(uu - gu, vv - gv)
    if k == 2:
        return bool(np.hypot(uu[0] - uu[1], vv[0] - vv[1]) > 1.0 or
                    np.median(dev) > 0.9)
    if np.percentile(dev, 70.0) > 0.65:
        return True
    if np.max(dev) > 1.4 and np.median(dev) > 0.35:
        return True
    return False


def _density(R):
    S = nd.gaussian_filter(R, 0.7)
    med = float(np.median(S))
    sig = 1.4826 * float(np.median(np.abs(S - med))) + 1e-6
    M = (S == nd.maximum_filter(S, size=3, mode='nearest')) & (S > med + 3.4 * sig)
    M[:4, :] = False
    M[-4:, :] = False
    M[:, :4] = False
    M[:, -4:] = False
    dens = float(np.count_nonzero(M)) / (128.0 * 128.0 / 100.0)
    return float(np.clip(dens, 0.5, 16.0))


def _analyze(P, Q, dens):
    gu, gv, _ = _corr_shift(P, Q, 11)
    w1 = int(round(np.clip(np.sqrt(2200.0 / dens), 32.0, 44.0)))
    if w1 % 2:
        w1 += 1
    U, V, Qn = _grid(P, Q, CS, w1, 10)
    nu = _non_uniform(U, V, Qn, gu, gv)
    return gu, gv, U, V, Qn, nu


def _deform(P, Q, gu, gv, U, V, Qn, dens):
    Uf, Vf = _fill_nodes(U, V, Qn, CS, 0.09, gu, gv)
    Qw = _warp(Q, Uf, Vf)

    w2 = int(round(np.clip(np.sqrt(1500.0 / dens), 24.0, 36.0)))
    if w2 % 2:
        w2 += 1
    RU, RV, Rq = _grid(P, Qw, CS, w2, 6)
    bad = (Rq < 0.08) | (~np.isfinite(RU)) | (~np.isfinite(RV)) | (np.hypot(RU, RV) > 6.5)
    RU[bad] = 0.0
    RV[bad] = 0.0
    U2 = Uf + RU
    V2 = Vf + RV

    Qw2 = _warp(Q, U2, V2)
    wf = int(round(np.clip(np.sqrt(1800.0 / dens), 20.0, 40.0)))
    if wf % 2:
        wf += 1
    wf = max(20, min(40, wf))
    y0 = 64 - wf // 2
    x0 = 64 - wf // 2
    a = P[y0:y0 + wf, x0:x0 + wf]
    b = Qw2[y0:y0 + wf, x0:x0 + wf]
    ru, rv, rq = _corr_shift(a, b, 4)
    if rq > 0.07 and np.isfinite(ru) and np.isfinite(rv):
        ru, rv = _refine_translation(a, b, ru, rv, its=5)
    else:
        ru = rv = 0.0

    uc, vc = _interp_field(CS, U2, V2, np.array([[63.5]]), np.array([[63.5]]))
    u = float(uc[0, 0] + ru)
    v = float(vc[0, 0] + rv)
    if not (np.isfinite(u) and np.isfinite(v)) or abs(u) > 14.0 or abs(v) > 14.0:
        return float(gu), float(gv)
    return u, v


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    P = A - G
    Q = B - G

    masked = np.count_nonzero((A == G) & (B == G)) > 8
    if masked:
        return _symmetric_rigid(P, Q)

    dens = 0.5 * (_density(P) + _density(Q))
    gu, gv, U, V, Qn, nu = _analyze(P, Q, dens)
    if not nu:
        return _symmetric_rigid(P, Q)

    gu2, gv2, U2, V2, Qn2, nu2 = _analyze(Q, P, dens)
    if not nu2 and np.hypot(gu, gv) < 2.6:
        return _symmetric_rigid(P, Q)

    return _deform(P, Q, gu, gv, U, V, Qn, dens)
