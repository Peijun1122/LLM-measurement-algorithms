import numpy as np
from scipy import ndimage as ndi
from scipy import signal
from scipy.optimize import linear_sum_assignment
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
    M = (ndi.gaussian_filter(R, 0.90, mode='nearest')
         - ndi.gaussian_filter(R, 2.65, mode='nearest'))
    q25, q50 = np.percentile(M, [25.0, 50.0])
    sig = (q50 - q25) / 0.67448975
    if (not np.isfinite(sig)) or sig < 1e-8:
        sig = 1.4826 * float(np.median(np.abs(M - q50)))
    if (not np.isfinite(sig)) or sig < 1e-8:
        sig = float(np.std(M)) + 1e-8
    return M / sig


def _detect(M, thr=1.65):
    mx = ndi.maximum_filter(M, size=3, mode='nearest')
    mask = (M >= mx) & (M > thr)
    mask[:4, :] = False
    mask[-4:, :] = False
    mask[:, :4] = False
    mask[:, -4:] = False
    ys, xs = np.nonzero(mask)
    if len(ys) < 24:
        mask = (M >= mx) & (M > 1.08)
        mask[:4, :] = False
        mask[-4:, :] = False
        mask[:, :4] = False
        mask[:, -4:] = False
        ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        z = np.zeros(0)
        return z, z, z

    c = M[ys, xs]
    q0 = np.log(np.maximum(c, 1e-5))
    l = np.log(np.maximum(M[ys, xs - 1], 0.14 * c))
    r = np.log(np.maximum(M[ys, xs + 1], 0.14 * c))
    u = np.log(np.maximum(M[ys - 1, xs], 0.14 * c))
    d = np.log(np.maximum(M[ys + 1, xs], 0.14 * c))

    dx = np.zeros_like(c)
    dy = np.zeros_like(c)
    den = l - 2.0 * q0 + r
    ok = den < -1e-7
    dx[ok] = np.clip(0.5 * (l[ok] - r[ok]) / den[ok], -0.72, 0.72)
    den = u - 2.0 * q0 + d
    ok = den < -1e-7
    dy[ok] = np.clip(0.5 * (u[ok] - d[ok]) / den[ok], -0.72, 0.72)
    return ys.astype(float) + dy, xs.astype(float) + dx, c


def _cap(ya, xa, ca, radius, limit):
    if len(ya) == 0:
        return ya, xa, ca
    r2 = (xa - 63.5) ** 2 + (ya - 63.5) ** 2
    keep = r2 < radius * radius
    ya, xa, ca = ya[keep], xa[keep], ca[keep]
    if len(ya) > limit:
        score = ca * np.exp(-0.5 * ((xa - 63.5) ** 2 + (ya - 63.5) ** 2) / (46.0 ** 2))
        idx = np.argsort(-score)[:limit]
        ya, xa, ca = ya[idx], xa[idx], ca[idx]
    return ya, xa, ca


def _zncc_patch(P, Q, cy, cx, w, R, sigma):
    h = w // 2
    y0, x0 = cy - h - R, cx - h - R
    y1, x1 = cy + h + R, cx + h + R
    if y0 < 0 or x0 < 0 or y1 > 128 or x1 > 128:
        return 0.0, 0.0, 0.0, True
    A = P[cy - h:cy + h, cx - h:cx + h]
    B = Q[y0:y1, x0:x1]
    g = np.exp(-0.5 * ((np.arange(w, dtype=float) - (w - 1) / 2.0) / sigma) ** 2)
    W = g[:, None] * g[None, :]
    SW = float(W.sum())
    am = float((W * A).sum() / SW)
    Ac = A - am
    varA = float((W * Ac * Ac).sum())
    if varA < 1e-9:
        return 0.0, 0.0, 0.0, True

    Vw = sliding_window_view(B, (w, w))
    bm = np.sum(Vw * W, axis=(-2, -1)) / SW
    b2 = np.sum(Vw * Vw * W, axis=(-2, -1)) / SW
    varB = np.maximum(b2 - bm * bm, 0.0)
    num = np.sum(Vw * (W * Ac), axis=(-2, -1))
    den = np.sqrt(np.maximum(varA * varB, 1e-14))
    C = np.where(varB > 1e-8, num / den, 0.0)
    oy, ox, pk, edge = _peak2d(C)
    j, i = np.unravel_index(np.argmax(C), C.shape)
    return float(np.clip((i - R) + ox, -8.2, 8.2)), float(np.clip((j - R) + oy, -8.2, 8.2)), float(pk), bool(edge)


def _coarse(P, Q, dens):
    w = 24 if dens > 0.026 else 32
    sigma = max(5.5, 0.31 * w)
    R = 8
    h = w // 2
    hR = h + R
    ic = np.array([24, 44, 64, 84, 104], int)
    centers = ic.astype(float) - 0.5
    g = np.arange(w, dtype=float) - (w - 1) / 2.0
    w1 = np.exp(-0.5 * (g / (0.27 * w)) ** 2)
    W = w1[:, None] * w1[None, :]
    SW = float(W.sum())

    eb = ndi.gaussian_filter(Q * Q, max(4.5, 0.31 * w), mode='constant')
    dg = np.arange(-R, R + 1, dtype=float)
    U = np.zeros((5, 5), float)
    V = np.zeros((5, 5), float)
    wt = np.zeros((5, 5), float)
    valid = np.zeros((5, 5), bool)

    for jj, cy in enumerate(ic):
        for ii, cx in enumerate(ic):
            A = P[cy - h:cy + h, cx - h:cx + h]
            Breg = Q[cy - hR:cy + hR, cx - hR:cx + hR]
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
            oy, ox, pk, edge = _peak2d(C)
            j, i = np.unravel_index(np.argmax(C), C.shape)
            conf = pk / np.sqrt(max(varA * SW, 1e-12))
            if (not np.isfinite(conf)) or conf < 0.055:
                continue
            U[jj, ii] = np.clip((i - R) + ox, -8.4, 8.4)
            V[jj, ii] = np.clip((j - R) + oy, -8.4, 8.4)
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
    U[~valid] = fu
    V[~valid] = fv

    Y, X = np.mgrid[:128, :128].astype(float)
    gy = (Y - centers[0]) / 20.0
    gx = (X - centers[0]) / 20.0
    du = ndi.map_coordinates(U, [gy, gx], order=1, mode='nearest')
    dv = ndi.map_coordinates(V, [gy, gx], order=1, mode='nearest')
    return du, dv


def _assign(ya, xa, ca, yb, xb, cb, U, V, gate):
    na, nb = len(ya), len(yb)
    if na == 0 or nb == 0:
        z = np.zeros(0)
        return z, z, z, z, z, z

    pu = ndi.map_coordinates(U, [ya, xa], order=1, mode='nearest')
    pv = ndi.map_coordinates(V, [ya, xa], order=1, mode='nearest')
    py = ya + pv
    px = xa + pu
    d2 = (yb[None, :] - py[:, None]) ** 2 + (xb[None, :] - px[:, None]) ** 2
    lr = np.log((ca[:, None] + 0.45) / (cb[None, :] + 0.45))
    cost = d2 + 0.12 * lr * lr
    g2 = gate * gate
    cost = np.where(d2 <= 1.45 * g2, cost, g2 + 2.0)

    # Dummy columns make unmatched particles legal without forcing a pairing.
    M = np.concatenate([cost, np.full((na, na), g2, float)], axis=1)
    rows, cols = linear_sum_assignment(M)
    sel = (cols < nb)
    rows, cols = rows[sel], cols[sel]
    if len(rows) == 0:
        z = np.zeros(0)
        return z, z, z, z, z, z
    ok = d2[rows, cols] < g2
    rows, cols = rows[ok], cols[ok]
    if len(rows) == 0:
        z = np.zeros(0)
        return z, z, z, z, z, z

    du = xb[cols] - xa[rows]
    dv = yb[cols] - ya[rows]
    return ya[rows], xa[rows], du, dv, ca[rows], cb[cols]


def _prior_field(ya, xa, du, dv, ca, cb, baseU, baseV, dens):
    if len(ya) < 4:
        return baseU.copy(), baseV.copy()
    pu = ndi.map_coordinates(baseU, [ya, xa], order=1, mode='nearest')
    pv = ndi.map_coordinates(baseV, [ya, xa], order=1, mode='nearest')
    ru, rv = du - pu, dv - pv
    rr = np.hypot(ru, rv)
    sc = max(0.35, 1.4826 * float(np.median(rr)))
    w = np.clip(np.sqrt(np.maximum(ca, 0.35) * np.maximum(cb, 0.35)) / 2.0, 0.25, 2.5)
    w /= (1.0 + (rr / (3.2 * sc)) ** 2)

    iy = np.clip(np.rint(ya).astype(int), 0, 127)
    ix = np.clip(np.rint(xa).astype(int), 0, 127)
    WT = np.zeros((128, 128), float)
    SU = np.zeros((128, 128), float)
    SV = np.zeros((128, 128), float)
    np.add.at(WT, (iy, ix), w)
    np.add.at(SU, (iy, ix), w * ru)
    np.add.at(SV, (iy, ix), w * rv)

    sig = np.sqrt(15.0 / (2.0 * np.pi * max(dens, 0.0012)))
    sig = float(np.clip(sig, 7.5, 19.0))
    gw = ndi.gaussian_filter(WT, sig, mode='nearest')
    gu = ndi.gaussian_filter(SU, sig, mode='nearest')
    gv = ndi.gaussian_filter(SV, sig, mode='nearest')
    eps = 1e-5
    U = np.clip(baseU + gu / (gw + eps), -8.6, 8.6)
    V = np.clip(baseV + gv / (gw + eps), -8.6, 8.6)
    return U, V


def _fallback(P, Q):
    for w, sig in ((30, 9.0), (42, 12.5), (52, 15.0)):
        u, v, pk, edge = _zncc_patch(P, Q, 64, 64, w, 8, sig)
        if pk > 0.035 and not edge:
            return float(u), float(v)
    return 0.0, 0.0


def _final_fit(ya, xa, du, dv, ca, cb, P, Q):
    n = len(ya)
    if n < 8:
        return _fallback(P, Q)

    rx = xa - 63.5
    ry = ya - 63.5
    r = np.hypot(rx, ry)
    nloc = int(np.count_nonzero(r < 50.0))
    dens = nloc / (np.pi * 50.0 * 50.0)
    if dens < 1.0e-4:
        dens = max(n, 1) / 16384.0
    h = float(np.clip(np.sqrt(30.0 / (2.0 * np.pi * dens)), 9.5, 35.0))

    rmax = min(3.2 * h, 61.0)
    sel = r < rmax
    if np.count_nonzero(sel) < 8:
        sel = np.ones(n, bool)
    x = rx[sel] / h
    y = ry[sel] / h
    D = np.column_stack([du[sel], dv[sel]])
    wbase = np.exp(-0.5 * (r[sel] / h) ** 2)
    ampw = np.clip(np.sqrt(np.maximum(ca[sel], 0.3) * np.maximum(cb[sel], 0.3)) / 2.0,
                   0.35, 2.5)
    w0 = wbase * ampw
    if w0.sum() < 1e-9:
        return _fallback(P, Q)

    neff = float(w0.sum() ** 2 / max((w0 * w0).sum(), 1e-12))
    if neff >= 12.0 and len(x) >= 8:
        X = np.column_stack([np.ones(len(x)), x, y, x * x, x * y, y * y])
        pen = np.array([0.0, 1e-4, 1e-4, 4e-3, 4e-3, 4e-3])
        deg = 2
    else:
        X = np.column_stack([np.ones(len(x)), x, y])
        pen = np.array([0.0, 1e-4, 1e-4])
        deg = 1

    w = w0.copy()
    coef = None
    for _ in range(6):
        sw = max(float(w.sum()), 1e-12)
        A = X.T @ (X * w[:, None]) + np.diag(pen * sw)
        rhs = X.T @ (w[:, None] * D)
        try:
            coef = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(A, rhs, rcond=None)[0]
        err = X @ coef - D
        ee = np.hypot(err[:, 0], err[:, 1])
        sc = max(0.28, 1.4826 * float(np.median(ee)))
        w = w0 / (1.0 + (ee / (2.0 * sc)) ** 2)

    if coef is None or not np.all(np.isfinite(coef)):
        return _fallback(P, Q)
    u = float(coef[0, 0])
    v = float(coef[0, 1])
    if deg == 2:
        cm = 8.25 / (h * h)
        u += float((coef[3, 0] + coef[5, 0]) * cm)
        v += float((coef[3, 1] + coef[5, 1]) * cm)
    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 9.5 or abs(v) > 9.5:
        return _fallback(P, Q)
    return float(np.clip(u, -8.8, 8.8)), float(np.clip(v, -8.8, 8.8))


def estimate(A, B, G):
    MA = _prep(A, G)
    MB = _prep(B, G)
    P = np.minimum(np.maximum(MA - 0.14, 0.0), 7.5)
    Q = np.minimum(np.maximum(MB - 0.14, 0.0), 7.5)

    ya0, xa0, ca0 = _detect(MA)
    yb0, xb0, cb0 = _detect(MB)
    dens = max(len(ya0), 8) / 16384.0
    if len(ya0) < 6 or len(yb0) < 6:
        return _fallback(P, Q)

    ya, xa, ca = _cap(ya0, xa0, ca0, 57.0, 260)
    yb, xb, cb = _cap(yb0, xb0, cb0, 67.0, 300)
    if len(ya) < 6 or len(yb) < 6:
        return _fallback(P, Q)

    U0, V0 = _coarse(P, Q, dens)
    m1 = _assign(ya, xa, ca, yb, xb, cb, U0, V0, 3.55)
    if len(m1[0]) < 5:
        return _fallback(P, Q)

    U1, V1 = _prior_field(m1[0], m1[1], m1[2], m1[3], m1[4], m1[5], U0, V0, dens)
    U1 = 0.35 * U0 + 0.65 * U1
    V1 = 0.35 * V0 + 0.65 * V1
    m2 = _assign(ya, xa, ca, yb, xb, cb, U1, V1, 2.55)

    if len(m2[0]) >= max(10, len(m1[0]) // 3):
        m = m2
    else:
        m = m1

    u, v = _final_fit(m[0], m[1], m[2], m[3], m[4], m[5], P, Q)
    if (not np.isfinite(u)) or (not np.isfinite(v)):
        return _fallback(P, Q)
    return float(u), float(v)
