import numpy as np
from scipy import ndimage as ndi
from scipy import signal
from numpy.lib.stride_tricks import sliding_window_view

_XY = [(x, y) for y in (-1.0, 0.0, 1.0) for x in (-1.0, 0.0, 1.0)]
_M9 = np.array([[1.0, x, y, x * x, x * y, y * y] for x, y in _XY], float)
_PINV9 = np.linalg.pinv(_M9)

def _peak2d(C):
    rows, cols = C.shape
    j, i = np.unravel_index(np.argmax(C), C.shape)
    pk = float(C[j, i])
    edge = (j == 0 or j == rows - 1 or i == 0 or i == cols - 1)
    ox = oy = 0.0
    ok = False
    if 0 < j < rows - 1 and 0 < i < cols - 1:
        D = C[j - 1:j + 2, i - 1:i + 2].astype(float)
        base = float(D.min())
        V = np.log(np.maximum(D - base + 0.03, 1e-5)).ravel()
        coef = _PINV9 @ V
        hxx, hxy, hyy = 2.0 * coef[3], coef[4], 2.0 * coef[5]
        det = hxx * hyy - hxy * hxy
        if hxx < -1e-8 and det > 1e-10:
            try:
                off = -np.linalg.solve(np.array([[hxx, hxy], [hxy, hyy]]),
                                       np.array([coef[1], coef[2]]))
                if abs(off[0]) <= 0.95 and abs(off[1]) <= 0.95:
                    ox, oy = float(off[0]), float(off[1])
                    ok = True
            except np.linalg.LinAlgError:
                ok = False
        if not ok:
            den = C[j, i - 1] - 2.0 * C[j, i] + C[j, i + 1]
            if den < -1e-10:
                ox = float(np.clip(0.5 * (C[j, i - 1] - C[j, i + 1]) / den, -0.7, 0.7))
            den = C[j - 1, i] - 2.0 * C[j, i] + C[j + 1, i]
            if den < -1e-10:
                oy = float(np.clip(0.5 * (C[j - 1, i] - C[j + 1, i]) / den, -0.7, 0.7))
    return oy, ox, pk, edge

def _prep(I, G):
    R = np.asarray(I, float) - np.asarray(G, float)
    R -= np.median(R)
    M = (ndi.gaussian_filter(R, 0.85, mode='nearest')
         - ndi.gaussian_filter(R, 2.6, mode='nearest'))
    q25, q50 = np.percentile(M, [25.0, 50.0])
    sig = (q50 - q25) / 0.67448975
    if (not np.isfinite(sig)) or sig < 1e-8:
        sig = 1.4826 * float(np.median(np.abs(M - q50)))
    if (not np.isfinite(sig)) or sig < 1e-8:
        sig = float(np.std(M)) + 1e-8
    return M / sig

def _detect(M, thr=1.55):
    mx = ndi.maximum_filter(M, size=3, mode='nearest')
    mask = (M >= mx) & (M > thr)
    mask[:3, :] = False; mask[-3:, :] = False
    mask[:, :3] = False; mask[:, -3:] = False
    ys, xs = np.nonzero(mask)
    if len(ys) < 16:
        mask = (M >= mx) & (M > 1.16)
        mask[:3, :] = False; mask[-3:, :] = False
        mask[:, :3] = False; mask[:, -3:] = False
        ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        z = np.zeros(0)
        return z, z, z

    c = M[ys, xs]
    q0 = np.log(np.maximum(c, 1e-5))
    l = np.log(np.maximum(M[ys, xs - 1], 0.12 * c))
    r = np.log(np.maximum(M[ys, xs + 1], 0.12 * c))
    u = np.log(np.maximum(M[ys - 1, xs], 0.12 * c))
    d = np.log(np.maximum(M[ys + 1, xs], 0.12 * c))

    dx = np.zeros_like(c); dy = np.zeros_like(c)
    den = l - 2.0 * q0 + r
    ok = den < -1e-7
    dx[ok] = np.clip(0.5 * (l[ok] - r[ok]) / den[ok], -0.7, 0.7)
    den = u - 2.0 * q0 + d
    ok = den < -1e-7
    dy[ok] = np.clip(0.5 * (u[ok] - d[ok]) / den[ok], -0.7, 0.7)
    amp = np.clip(c, 0.4, 6.0)
    return ys.astype(float) + dy, xs.astype(float) + dx, amp

def _zncc_local(P, Q, w, sigma, cu=0.0, cv=0.0, R=2):
    h = w // 2
    ay = 64 - h; ax = 64 - h
    icu = int(np.clip(round(float(cu)), -9, 9))
    icv = int(np.clip(round(float(cv)), -9, 9))
    by = ay + icv - R; bx = ax + icu - R
    if by < 0 or bx < 0 or by + w + 2 * R > 128 or bx + w + 2 * R > 128:
        return float(icu), float(icv), 0.0, True

    A = P[ay:ay + w, ax:ax + w]
    B = Q[by:by + w + 2 * R, bx:bx + w + 2 * R]
    g = np.exp(-0.5 * ((np.arange(w, dtype=float) - (w - 1) / 2.0) / sigma) ** 2)
    W = g[:, None] * g[None, :]
    SW = float(W.sum())
    am = float((W * A).sum() / SW)
    Ac = A - am
    varA = float((W * Ac * Ac).sum())
    if varA < 1e-9:
        return float(icu), float(icv), 0.0, True

    Vw = sliding_window_view(B, (w, w))
    bm = np.sum(Vw * W, axis=(-2, -1)) / SW
    b2 = np.sum(Vw * Vw * W, axis=(-2, -1)) / SW
    varB = np.maximum(b2 - bm * bm, 0.0)
    num = np.sum(Vw * (W * Ac), axis=(-2, -1))
    den = np.sqrt(np.maximum(varA * varB, 1e-14))
    C = np.where(varB > 1e-8, num / den, 0.0)

    oy, ox, pk, edge = _peak2d(C)
    j, i = np.unravel_index(np.argmax(C), C.shape)
    dx = icu + (i - R) + ox
    dy = icv + (j - R) + oy
    return float(np.clip(dx, -9.0, 9.0)), float(np.clip(dy, -9.0, 9.0)), float(pk), bool(edge)

def _fallback(M, N):
    P = np.minimum(np.maximum(M - 0.20, 0.0), 8.0)
    Q = np.minimum(np.maximum(N - 0.20, 0.0), 8.0)
    u, v, pk, edge = _zncc_local(P, Q, 44, 13.0, 0.0, 0.0, 8)
    if pk < 0.015:
        u, v, _, _ = _zncc_local(M, N, 48, 14.0, 0.0, 0.0, 8)
    return float(u), float(v)

def _coarse(P, Q):
    ic = np.array([24, 44, 64, 84, 104], int)
    centers = ic.astype(float) - 0.5
    w, R = 32, 8
    h = w // 2
    g = np.arange(w, dtype=float) - (w - 1) / 2.0
    w1 = np.exp(-0.5 * (g / 8.0) ** 2)
    W = w1[:, None] * w1[None, :]
    SW = float(W.sum())
    eb = ndi.gaussian_filter(Q * Q, 8.0, mode='constant')
    dg = np.arange(-R, R + 1, dtype=float)
    U = np.zeros((5, 5), float); V = np.zeros((5, 5), float)
    wt = np.zeros((5, 5), float); valid = np.zeros((5, 5), bool)

    for jj, cy in enumerate(ic):
        for ii, cx in enumerate(ic):
            A = P[cy - h:cy + h, cx - h:cx + h]
            Breg = Q[cy - 24:cy + 24, cx - 24:cx + 24]
            ma = float((W * A).sum() / SW)
            Ac = (A - ma) * W
            varA = float((W * (A - ma) ** 2).sum())
            if varA < 1e-10:
                continue
            num = signal.fftconvolve(Breg, Ac[::-1, ::-1], mode='valid')
            yy = (cy - 0.5) + dg[:, None] + np.zeros((1, 2 * R + 1))
            xx = (cx - 0.5) + dg[None, :] + np.zeros((2 * R + 1, 1))
            ebs = ndi.map_coordinates(eb, [yy, xx], order=1, mode='nearest')
            C = num / np.sqrt(np.maximum(ebs, 1e-12))
            dyk, dxk, pk, edge = _peak2d(C)
            conf = pk / np.sqrt(max(varA * SW, 1e-12))
            if (not np.isfinite(conf)) or conf < 0.075:
                continue
            U[jj, ii] = np.clip(dxk, -8.2, 8.2)
            V[jj, ii] = np.clip(dyk, -8.2, 8.2)
            wt[jj, ii] = max(conf, 0.0) ** 2
            valid[jj, ii] = True

    sw = float(wt.sum())
    if sw > 1e-12:
        fu = float((U * wt).sum() / sw)
        fv = float((V * wt).sum() / sw)
    else:
        fu = fv = 0.0
    if valid.sum() < 3:
        fu = fv = 0.0
    U[~valid] = fu; V[~valid] = fv
    U = np.clip(U, -8.4, 8.4); V = np.clip(V, -8.4, 8.4)

    Y, X = np.mgrid[:128, :128].astype(float)
    gy = (Y - centers[0]) / 20.0
    gx = (X - centers[0]) / 20.0
    du = ndi.map_coordinates(U, [gy, gx], order=1, mode='nearest')
    dv = ndi.map_coordinates(V, [gy, gx], order=1, mode='nearest')
    return du, dv

def _soft_match(ya, xa, wa, yb, xb, wb, fu, fv, gate, sigma):
    na, nb = len(ya), len(yb)
    if na == 0 or nb == 0:
        z = np.zeros(0)
        return z, z, z, z, z
    py = ya + ndi.map_coordinates(fv, [ya, xa], order=1, mode='nearest')
    px = xa + ndi.map_coordinates(fu, [ya, xa], order=1, mode='nearest')
    d2 = (yb[None, :] - py[:, None]) ** 2 + (xb[None, :] - px[:, None]) ** 2
    inside = d2 <= gate * gate
    q = np.sqrt(wa)[:, None] * np.sqrt(wb)[None, :] * np.exp(-0.5 * d2 / (sigma * sigma))
    q = np.where(inside, q, 0.0)
    base = np.exp(-0.5 * gate * gate / (sigma * sigma)) * np.sqrt(
        max(float(np.mean(wa)) * float(np.mean(wb)), 1e-12))
    rowsum = q.sum(axis=1)
    colsum = q.sum(axis=0)
    prow = q / (rowsum[:, None] + base + 1e-15)
    pcol = q / (colsum[None, :] + base + 1e-15)
    prod = prow * pcol
    sp = prod.sum(axis=1)
    good = sp > 1e-5
    if not np.any(good):
        z = np.zeros(0)
        return z, z, z, z, z
    dxm = xb[None, :] - xa[:, None]
    dym = yb[None, :] - ya[:, None]
    du = (prod * dxm).sum(axis=1)[good] / sp[good]
    dv = (prod * dym).sum(axis=1)[good] / sp[good]
    conf = np.clip(sp[good], 0.03, 1.0)
    return ya[good], xa[good], du, dv, wa[good] * conf

def _refine_field(ya, xa, du, dv, wobs, base_u, base_v):
    n = len(ya)
    if n < 2:
        return base_u.copy(), base_v.copy()
    pu = ndi.map_coordinates(base_u, [ya, xa], order=1, mode='nearest')
    pv = ndi.map_coordinates(base_v, [ya, xa], order=1, mode='nearest')
    rr = np.hypot(du - pu, dv - pv)
    sc = max(0.30, 1.4826 * float(np.median(rr)))
    w = wobs / (1.0 + (rr / (3.0 * sc)) ** 2)

    y0 = np.clip(np.floor(ya).astype(int), 0, 126)
    x0 = np.clip(np.floor(xa).astype(int), 0, 126)
    fy = np.clip(ya - y0, 0.0, 1.0); fx = np.clip(xa - x0, 0.0, 1.0)
    WT = np.zeros((128, 128), float)
    SU = np.zeros((128, 128), float)
    SV = np.zeros((128, 128), float)
    ys = (y0, y0, y0 + 1, y0 + 1)
    xs = (x0, x0 + 1, x0, x0 + 1)
    ww = (w * (1 - fy) * (1 - fx), w * (1 - fy) * fx,
          w * fy * (1 - fx), w * fy * fx)
    for yy, xx, q in zip(ys, xs, ww):
        np.add.at(WT, (yy, xx), q)
        np.add.at(SU, (yy, xx), q * du)
        np.add.at(SV, (yy, xx), q * dv)
    dens = n / float(128 * 128)
    sig = np.sqrt(10.0 / (2.0 * np.pi * max(dens, 1e-8)))
    sig = float(np.clip(sig, 6.0, 20.0))
    gw = ndi.gaussian_filter(WT, sig, mode='nearest')
    gu = ndi.gaussian_filter(SU, sig, mode='nearest')
    gv = ndi.gaussian_filter(SV, sig, mode='nearest')
    eps = 1e-6
    U = (gu + eps * base_u) / (gw + eps)
    V = (gv + eps * base_v) / (gw + eps)
    return U, V

def _basis(x, y, deg):
    if deg == 1:
        return np.column_stack([np.ones(len(x)), x, y])
    if deg == 2:
        return np.column_stack([np.ones(len(x)), x, y, x * x, x * y, y * y])
    return np.column_stack([np.ones(len(x)), x, y, x * x, x * y, y * y,
                            x ** 3, x * x * y, x * y * y, y ** 3])

def _fit_one(rx, ry, du, dv, wobs, h, deg):
    r = np.hypot(rx, ry)
    sel = r < min(3.15 * h, 61.0)
    if np.count_nonzero(sel) < max(6, 2 * (deg + 1)):
        return None
    x = rx[sel] / h; y = ry[sel] / h
    D = np.column_stack([du[sel], dv[sel]])
    w0 = np.exp(-0.5 * (r[sel] / h) ** 2) * np.clip(wobs[sel], 0.04, 4.0)
    if w0.sum() < 1e-10:
        return None
    X = _basis(x, y, deg)
    if deg == 1:
        pen = np.array([0.0, 1e-4, 1e-4])
    elif deg == 2:
        pen = np.array([0.0, 1e-4, 1e-4, 1.2e-3, 1.2e-3, 1.2e-3])
    else:
        pen = np.array([0.0, 1e-4, 1e-4, 1.2e-3, 1.2e-3, 1.2e-3,
                        1.5e-2, 1.5e-2, 1.5e-2, 1.5e-2])

    w = w0.copy()
    coef = None; Ainv = None
    for _ in range(4):
        sw = max(float(w.sum()), 1e-12)
        A = X.T @ (X * w[:, None]) + np.diag(pen * sw)
        rhs = X.T @ (w[:, None] * D)
        try:
            Ainv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            return None
        coef = Ainv @ rhs
        err = X @ coef - D
        ee = np.hypot(err[:, 0], err[:, 1])
        sc = max(0.18, 1.4826 * float(np.median(ee)))
        w = w0 / (1.0 + (ee / (2.0 * sc)) ** 2)

    if coef is None or not np.all(np.isfinite(coef)):
        return None
    sw = max(float(w.sum()), 1e-12)
    neff = sw * sw / max(float((w * w).sum()), 1e-12)
    if neff < deg + 2.5:
        return None
    A = X.T @ (X * w[:, None]) + np.diag(pen * sw)
    try:
        Ainv = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return None
    err = X @ coef - D
    r2 = np.sum(err * err, axis=1)
    hd = w * np.einsum('ij,jk,ik->i', X, Ainv, X)
    hd = np.clip(hd, 0.0, 0.88)
    press = float(np.sum(w * r2 / ((1.0 - hd) ** 2)) / sw)
    if not np.isfinite(press):
        return None

    u = float(coef[0, 0]); v = float(coef[0, 1])
    if deg >= 2:
        cmean = 8.25 / (h * h)
        u += float((coef[3, 0] + coef[5, 0]) * cmean)
        v += float((coef[3, 1] + coef[5, 1]) * cmean)
    return press, u, v, deg

def _final_fit(ya, xa, du, dv, wobs, M, N):
    if len(ya) < 8:
        return _fallback(M, N)
    rx = xa - 63.5; ry = ya - 63.5
    r = np.hypot(rx, ry)
    nloc = int(np.count_nonzero(r < 50.0))
    h0 = float(np.clip(np.sqrt(45000.0 / max(nloc, 1)), 11.0, 34.0))
    hs = [max(9.0, 0.65 * h0), h0, min(40.0, 1.35 * h0)]

    fits = []
    for h in hs:
        for deg in (1, 2, 3):
            fit = _fit_one(rx, ry, du, dv, wobs, h, deg)
            if fit is not None:
                fits.append(fit)
    if not fits:
        return _fallback(M, N)

    fits.sort(key=lambda z: z[0])
    best = fits[0]
    if not (np.isfinite(best[1]) and np.isfinite(best[2])):
        return _fallback(M, N)
    return float(best[1]), float(best[2])

def _direct_dense(M, N):
    P = np.minimum(np.maximum(M - 0.18, 0.0), 8.0)
    Q = np.minimum(np.maximum(N - 0.18, 0.0), 8.0)
    u24, v24, pk24, ed24 = _zncc_local(P, Q, 24, 7.5, 0.0, 0.0, 8)
    if pk24 < 0.035 or ed24:
        u32, v32, pk32, _ = _zncc_local(P, Q, 32, 10.0, 0.0, 0.0, 8)
        if pk32 > pk24:
            u24, v24, pk24 = u32, v32, pk32

    u20, v20, pk20, ed20 = _zncc_local(P, Q, 20, 6.3, u24, v24, 2)
    u16, v16, pk16, ed16 = _zncc_local(P, Q, 16, 5.1, u20, v20, 2)

    d = np.hypot(u16 - u20, v16 - v20)
    if (not ed16) and pk16 > 0.075 and (d < 0.75 or pk16 > pk20):
        u, v, pk = u16, v16, pk16
    else:
        u, v, pk = u20, v20, pk20

    if (not np.isfinite(u)) or (not np.isfinite(v)) or pk < 0.03:
        return None
    if abs(u) > 9.2 or abs(v) > 9.2:
        return None
    return float(u), float(v), float(pk)

def estimate(A, B, G):
    M = _prep(A, G)
    N = _prep(B, G)
    ya, xa, wa = _detect(M)
    npart = len(ya)

    if npart >= 200:
        ans = _direct_dense(M, N)
        if ans is not None:
            return ans[0], ans[1]

    yb, xb, wb = _detect(N)
    if len(ya) < 4 or len(yb) < 4:
        return _fallback(M, N)

    U, V = _coarse(M, N)

    m1 = _soft_match(ya, xa, wa, yb, xb, wb, U, V, 3.15, 1.30)
    if len(m1[0]) < 5:
        return _fallback(M, N)
    U, V = _refine_field(m1[0], m1[1], m1[2], m1[3], m1[4], U, V)

    m2 = _soft_match(ya, xa, wa, yb, xb, wb, U, V, 2.55, 0.98)
    if len(m2[0]) >= max(8, len(m1[0]) // 3):
        m = m2
    else:
        m = m1

    u, v = _final_fit(m[0], m[1], m[2], m[3], m[4], M, N)
    if not (np.isfinite(u) and np.isfinite(v)):
        u, v = _fallback(M, N)
    return float(u), float(v)
