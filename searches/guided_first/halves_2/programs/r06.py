import numpy as np
from scipy import ndimage as ndi
from scipy import signal

_XY = [(x, y) for y in (-1.0, 0.0, 1.0) for x in (-1.0, 0.0, 1.0)]
_M9 = np.array([[1.0, x, y, x * x, x * y, y * y] for x, y in _XY], float)
_PINV9 = np.linalg.pinv(_M9)


def _prep(I, G):
    R = np.asarray(I, float) - np.asarray(G, float)
    R -= np.median(R)
    M = ndi.gaussian_filter(R, 0.9, mode='nearest') - ndi.gaussian_filter(R, 2.6, mode='nearest')
    q50, q25 = np.percentile(M, [50.0, 25.0])
    sig = (q50 - q25) / 0.67448975
    if not np.isfinite(sig) or sig < 1e-8:
        sig = 1.4826 * float(np.median(np.abs(M - q50)))
    if not np.isfinite(sig) or sig < 1e-8:
        sig = float(np.std(M)) + 1e-8
    return M / sig


def _detect(M, thr=1.65):
    mx = ndi.maximum_filter(M, size=3, mode='nearest')
    mask = (M >= mx) & (M > thr)
    mask[:5, :] = False
    mask[-5:, :] = False
    mask[:, :5] = False
    mask[:, -5:] = False
    ys, xs = np.nonzero(mask)
    if len(ys) < 24:
        mask = (M >= mx) & (M > 1.15)
        mask[:5, :] = False
        mask[-5:, :] = False
        mask[:, :5] = False
        mask[:, -5:] = False
        ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)

    c = M[ys, xs]
    q0 = np.log(np.maximum(c, 1e-5))
    l = np.log(np.maximum(M[ys, xs - 1], 0.12 * c))
    r = np.log(np.maximum(M[ys, xs + 1], 0.12 * c))
    u = np.log(np.maximum(M[ys - 1, xs], 0.12 * c))
    d = np.log(np.maximum(M[ys + 1, xs], 0.12 * c))

    dx = np.zeros_like(c)
    den = l - 2.0 * q0 + r
    ok = den < -1e-7
    dx[ok] = np.clip(0.5 * (l[ok] - r[ok]) / den[ok], -0.7, 0.7)

    dy = np.zeros_like(c)
    den = u - 2.0 * q0 + d
    ok = den < -1e-7
    dy[ok] = np.clip(0.5 * (u[ok] - d[ok]) / den[ok], -0.7, 0.7)

    ya = ys.astype(float) + dy
    xa = xs.astype(float) + dx

    # Only particles within useful context range of the centre.
    keep = ((xa - 63.5) ** 2 + (ya - 63.5) ** 2) < 62.0 ** 2
    ya, xa, c = ya[keep], xa[keep], c[keep]
    if len(ya) > 320:
        idx = np.argsort(c)[-320:]
        ya, xa, c = ya[idx], xa[idx], c[idx]
    return ya, xa, c


def _subpeak(C):
    j, i = np.unravel_index(np.argmax(C), C.shape)
    n = C.shape[0]
    pk = float(C[j, i])
    dx = dy = 0.0
    if 1 <= j < n - 1 and 1 <= i < n - 1:
        C3 = C[j - 1:j + 2, i - 1:i + 2]
        if C3.min() > 0.02:
            V = np.log(C3)
        else:
            V = np.log(np.maximum(C3 - C3.min() + 0.03, 1e-6))
        coef = _PINV9 @ V.ravel()
        hxx, hxy, hyy = 2.0 * coef[3], coef[4], 2.0 * coef[5]
        det = hxx * hyy - hxy * hxy
        ok = False
        if hxx < -1e-7 and det > 1e-9:
            try:
                off = -np.linalg.solve(np.array([[hxx, hxy], [hxy, hyy]], float),
                                       np.array([coef[1], coef[2]], float))
                if abs(off[0]) <= 0.95 and abs(off[1]) <= 0.95:
                    dx, dy = float(off[0]), float(off[1])
                    ok = True
            except np.linalg.LinAlgError:
                ok = False
        if not ok:
            den = C[j, i - 1] - 2.0 * C[j, i] + C[j, i + 1]
            if den < -1e-10:
                dx = float(np.clip(0.5 * (C[j, i - 1] - C[j, i + 1]) / den, -0.7, 0.7))
            den = C[j - 1, i] - 2.0 * C[j, i] + C[j + 1, i]
            if den < -1e-10:
                dy = float(np.clip(0.5 * (C[j - 1, i] - C[j + 1, i]) / den, -0.7, 0.7))
    return j, i, dy, dx, pk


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
    U = np.zeros((5, 5), float)
    V = np.zeros((5, 5), float)
    wt = np.zeros((5, 5), float)
    valid = np.zeros((5, 5), bool)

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
            j, i, dy, dx, pk = _subpeak(C)
            conf = pk / np.sqrt(max(varA * SW, 1e-12))
            if not np.isfinite(conf) or conf < 0.075:
                continue
            U[jj, ii] = np.clip((i - R) + dx, -8.2, 8.2)
            V[jj, ii] = np.clip((j - R) + dy, -8.2, 8.2)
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


def _match_templates(M, Qtm, ya, xa, U, V, R=3):
    p = 3
    off = np.arange(-p, p + 1, dtype=float)
    gg = np.exp(-0.5 * (off / 1.75) ** 2)
    W = gg[:, None] * gg[None, :]
    SW = float(W.sum())

    pu = ndi.map_coordinates(U, [ya, xa], order=1, mode='nearest')
    pv = ndi.map_coordinates(V, [ya, xa], order=1, mode='nearest')
    PAD = 26
    Qpad = np.pad(Qtm, PAD, mode='constant')
    win = 7
    view = np.lib.stride_tricks.sliding_window_view

    oy, ox = [], [], []
    du, dv, ww = [], [], []
    for k in range(len(ya)):
        iy = int(round(float(ya[k])))
        ix = int(round(float(xa[k])))
        if iy - p < 0 or ix - p < 0 or iy + p >= 128 or ix + p >= 128:
            continue
        T = M[iy - p:iy + p + 1, ix - p:ix + p + 1]
        Tm = float((W * T).sum() / SW)
        Tc = T - Tm
        varT = float((W * Tc * Tc).sum())
        if not np.isfinite(varT) or varT < 1e-4:
            continue

        baseu = int(np.floor(float(pu[k]) + 0.5))
        basev = int(np.floor(float(pv[k]) + 0.5))
        baseu = max(-9, min(9, baseu))
        basev = max(-9, min(9, basev))

        qy0 = iy - p + basev - R + PAD
        qx0 = ix - p + baseu - R + PAD
        L = win + 2 * R
        reg = Qpad[qy0:qy0 + L, qx0:qx0 + L]
        Pts = view(reg, (win, win))  # (2R+1, 2R+1, 7, 7)
        qmean = np.sum(Pts * W, axis=(-2, -1)) / SW
        qc = Pts - qmean[..., None, None]
        wTc = W * Tc
        num = np.sum(qc * wTc[None, None, :, :], axis=(-2, -1))
        varQ = np.sum(qc * qc * W[None, None, :, :], axis=(-2, -1))
        C = num / np.sqrt(np.maximum(varT * varQ, 1e-12))
        C = np.where(varQ > 1e-6, C, 0.0)

        j, i, dys, dxs, pk = _subpeak(C)
        if pk < 0.025:
            continue
        edge = (j == 0 or j == 2 * R or i == 0 or i == 2 * R)
        tu = baseu + (i - R) + dxs
        tv = basev + (j - R) + dys
        if abs(tu) > 9.0 or abs(tv) > 9.0:
            continue

        w = max(pk, 0.0) ** 2 * float(np.clip(np.sqrt(varT), 0.2, 2.5))
        if edge:
            w *= 0.15
        if not np.isfinite(w) or w < 1e-4:
            continue
        oy.append(float(ya[k]))
        ox.append(float(xa[k]))
        du.append(float(tu))
        dv.append(float(tv))
        ww.append(float(w))
    return (np.array(oy), np.array(ox), np.array(du), np.array(dv), np.array(ww))


def _field_from_obs(ya, xa, du, dv, wobs, baseU, baseV):
    if len(ya) < 3 or wobs.sum() < 1e-8:
        return baseU.copy(), baseV.copy()
    pu = ndi.map_coordinates(baseU, [ya, xa], order=1, mode='nearest')
    pv = ndi.map_coordinates(baseV, [ya, xa], order=1, mode='nearest')
    ru, rv = du - pu, dv - pv
    rr = np.hypot(ru, rv)
    sc = max(0.28, 1.4826 * float(np.median(rr)))
    w = wobs / (1.0 + (rr / (3.0 * sc)) ** 2)

    y0 = np.clip(np.floor(ya).astype(int), 0, 126)
    x0 = np.clip(np.floor(xa).astype(int), 0, 126)
    fy = np.clip(ya - y0, 0.0, 1.0)
    fx = np.clip(xa - x0, 0.0, 1.0)
    WT = np.zeros((128, 128), float)
    SU = np.zeros((128, 128), float)
    SV = np.zeros((128, 128), float)
    ys = (y0, y0, y0 + 1, y0 + 1)
    xs = (x0, x0 + 1, x0, x0 + 1)
    ww = (w * (1 - fy) * (1 - fx), w * (1 - fy) * fx,
          w * fy * (1 - fx), w * fy * fx)
    for yy, xx, q in zip(ys, xs, ww):
        np.add.at(WT, (yy, xx), q)
        np.add.at(SU, (yy, xx), q * ru)
        np.add.at(SV, (yy, xx), q * rv)

    dens = max(len(ya), 1) / float(128 * 128)
    sig = np.sqrt(9.0 / (2.0 * np.pi * dens))
    sig = float(np.clip(sig, 5.0, 16.0))
    gw = ndi.gaussian_filter(WT, sig, mode='nearest')
    gu = ndi.gaussian_filter(SU, sig, mode='nearest')
    gv = ndi.gaussian_filter(SV, sig, mode='nearest')
    eps = 1e-4
    U = baseU + (gu + eps * 0.0) / (gw + eps)
    V = baseV + (gv + eps * 0.0) / (gw + eps)
    return np.clip(U, -9.0, 9.0), np.clip(V, -9.0, 9.0)


def _fallback(P, Q):
    w, R = 48, 8
    h = w // 2
    g = np.arange(w, dtype=float) - (w - 1) / 2.0
    w1 = np.exp(-0.5 * (g / 12.0) ** 2)
    W = w1[:, None] * w1[None, :]
    SW = float(W.sum())
    A = P[40:40 + w, 40:40 + w]
    Breg = Q[32:96, 32:96]
    ma = float((W * A).sum() / SW)
    Ac = (A - ma) * W
    varA = float((W * (A - ma) ** 2).sum())
    if varA < 1e-12:
        return 0.0, 0.0
    num = signal.fftconvolve(Breg, Ac[::-1, ::-1], mode='valid')
    eb = ndi.gaussian_filter(Q * Q, 12.0, mode='constant')
    dg = np.arange(-R, R + 1, dtype=float)
    yy = 63.5 + dg[:, None] + np.zeros((1, 2 * R + 1))
    xx = 63.5 + dg[None, :] + np.zeros((2 * R + 1, 1))
    ebs = ndi.map_coordinates(eb, [yy, xx], order=1, mode='nearest')
    C = num / np.sqrt(np.maximum(ebs, 1e-12))
    j, i, dy, dx, _ = _subpeak(C)
    return float((i - R) + dx), float((j - R) + dy)


def _local_fit(ya, xa, du, dv, wobs):
    rx = xa - 63.5
    ry = ya - 63.5
    r = np.hypot(rx, ry)
    nloc = int(np.count_nonzero(r < 50.0))
    h = np.sqrt(60000.0 / max(nloc, 1))
    h = float(np.clip(h, 10.0, 42.0))
    rmax = min(3.3 * h, 62.0)
    sel = r < rmax
    if np.count_nonzero(sel) < 10:
        sel = np.ones(len(r), bool)

    x = rx[sel] / h
    y = ry[sel] / h
    D = np.column_stack([du[sel], dv[sel]])
    rr = r[sel]
    w0 = np.exp(-0.5 * (rr / h) ** 2) * np.clip(wobs[sel], 0.02, 4.0)
    if w0.sum() < 1e-10:
        return None
    neff = float((w0.sum() ** 2) / max((w0 * w0).sum(), 1e-12))

    if neff < 5.0:
        X = np.ones((len(x), 1), float)
        pen = np.array([0.0])
        degree = 0
    elif neff < 10.5:
        X = np.column_stack([np.ones(len(x)), x, y])
        pen = np.array([0.0, 1e-4, 1e-4])
        degree = 1
    else:
        X = np.column_stack([np.ones(len(x)), x, y, x * x, x * y, y * y])
        qpen = 1.5e-2 if neff < 16.0 else 1.2e-3
        pen = np.array([0.0, 1e-4, 1e-4, qpen, qpen, qpen])
        degree = 2

    w = w0.copy()
    coef = None
    for _ in range(5):
        sw = max(float(w.sum()), 1e-12)
        Amat = X.T @ (X * w[:, None]) + np.diag(pen * sw)
        rhs = X.T @ (w[:, None] * D)
        try:
            coef = np.linalg.solve(Amat, rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(Amat, rhs, rcond=None)[0]
        err = X @ coef - D
        ee = np.hypot(err[:, 0], err[:, 1])
        sc = max(0.20, 1.4826 * float(np.median(ee)))
        w = w0 / (1.0 + (ee / (2.0 * sc)) ** 2)

    if coef is None or not np.all(np.isfinite(coef)):
        return None
    u = float(coef[0, 0])
    v = float(coef[0, 1])
    if degree == 2:
        cmean = 8.25 / (h * h)
        u += float((coef[3, 0] + coef[5, 0]) * cmean)
        v += float((coef[3, 1] + coef[5, 1]) * cmean)
    return u, v


def estimate(A, B, G):
    MA = _prep(A, G)
    MB = _prep(B, G)
    P = np.minimum(np.maximum(MA - 0.20, 0.0), 8.0)
    Q = np.minimum(np.maximum(MB - 0.20, 0.0), 8.0)
    TMA = np.clip(MA, -2.5, 8.0)
    Qtm = np.clip(MB, -2.5, 8.0)

    ya, xa, _ = _detect(MA)
    if len(ya) < 5:
        gu, gv = _fallback(P, Q)
        return float(gu), float(gv)

    U0, V0 = _coarse(P, Q)
    m1 = _match_templates(TMA, Qtm, ya, xa, U0, V0, R=3)
    if len(m1[0]) < 5:
        gu, gv = _fallback(P, Q)
        return float(gu), float(gv)

    U1, V1 = _field_from_obs(m1[0], m1[1], m1[2], m1[3], m1[4], U0, V0)
    m2 = _match_templates(TMA, Qtm, ya, xa, U1, V1, R=2)

    if len(m2[0]) >= max(8, len(m1[0]) // 3):
        m = m2
    else:
        m = m1

    ans = _local_fit(m[0], m[1], m[2], m[3], m[4])
    if ans is None:
        gu, gv = _fallback(P, Q)
        return float(gu), float(gv)
    u, v = ans
    if not np.isfinite(u) or not np.isfinite(v):
        u, v = _fallback(P, Q)
    return float(u), float(v)
