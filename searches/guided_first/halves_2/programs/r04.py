import numpy as np
from scipy import ndimage as ndi
from scipy import signal


def _prep(I, G):
    R = np.asarray(I, float) - np.asarray(G, float)
    R -= np.median(R)
    M = ndi.gaussian_filter(R, 0.85, mode='nearest') - ndi.gaussian_filter(R, 2.7, mode='nearest')
    q50, q25 = np.percentile(M, [50.0, 25.0])
    sig = (q50 - q25) / 0.67448975
    if not np.isfinite(sig) or sig < 1e-8:
        sig = 1.4826 * float(np.median(np.abs(M - q50)))
    if not np.isfinite(sig) or sig < 1e-8:
        sig = float(np.std(M)) + 1e-8
    return M / sig


def _detect(M, thr=1.55):
    mx = ndi.maximum_filter(M, size=3, mode='nearest')
    mask = (M >= mx) & (M > thr)
    mask[:3, :] = False
    mask[-3:, :] = False
    mask[:, :3] = False
    mask[:, -3:] = False
    ys, xs = np.nonzero(mask)
    if len(ys) < 16:
        mask = (M >= mx) & (M > 1.18)
        mask[:3, :] = False
        mask[-3:, :] = False
        mask[:, :3] = False
        mask[:, -3:] = False
        ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)

    c = M[ys, xs]
    q0 = np.log(np.maximum(c, 1e-6))
    l = np.log(np.maximum(M[ys, xs - 1], 0.12 * c))
    r = np.log(np.maximum(M[ys, xs + 1], 0.12 * c))
    u = np.log(np.maximum(M[ys - 1, xs], 0.12 * c))
    d = np.log(np.maximum(M[ys + 1, xs], 0.12 * c))

    dx = np.zeros_like(c)
    den = l - 2.0 * q0 + r
    ok = den < -1e-7
    dx[ok] = np.clip(0.5 * (l[ok] - r[ok]) / den[ok], -0.72, 0.72)

    dy = np.zeros_like(c)
    den = u - 2.0 * q0 + d
    ok = den < -1e-7
    dy[ok] = np.clip(0.5 * (u[ok] - d[ok]) / den[ok], -0.72, 0.72)

    amp = np.clip(c, 0.5, 6.0)
    return ys.astype(float) + dy, xs.astype(float) + dx, amp


def _subpeak(C):
    j, i = np.unravel_index(np.argmax(C), C.shape)
    pk = float(C[j, i])
    dx = dy = 0.0
    if 0 < i < C.shape[1] - 1:
        den = C[j, i - 1] - 2.0 * C[j, i] + C[j, i + 1]
        if den < -1e-12:
            dx = float(np.clip(0.5 * (C[j, i - 1] - C[j, i + 1]) / den, -0.65, 0.65))
    if 0 < j < C.shape[0] - 1:
        den = C[j - 1, i] - 2.0 * C[j, i] + C[j + 1, i]
        if den < -1e-12:
            dy = float(np.clip(0.5 * (C[j - 1, i] - C[j + 1, i]) / den, -0.65, 0.65))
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
            U[jj, ii] = (i - R) + dx
            V[jj, ii] = (j - R) + dy
            wt[jj, ii] = max(conf, 0.0) ** 2
            valid[jj, ii] = True

    sw = float(wt.sum())
    if sw > 1e-12:
        fu = float((U * wt).sum() / sw)
        fv = float((V * wt).sum() / sw)
    else:
        fu = fv = 0.0
    U[~valid] = fu
    V[~valid] = fv
    U = np.clip(U, -8.2, 8.2)
    V = np.clip(V, -8.2, 8.2)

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

    dxm = xb[None, :] - xa[:, None]
    dym = yb[None, :] - ya[:, None]
    good = sp > 1e-5
    if not np.any(good):
        z = np.zeros(0)
        return z, z, z, z, z

    du = (prod * dxm).sum(axis=1)[good] / sp[good]
    dv = (prod * dym).sum(axis=1)[good] / sp[good]
    conf = np.clip(sp[good], 0.03, 1.0)
    wout = wa[good] * conf
    return ya[good], xa[good], du, dv, wout


def _refine_field(ya, xa, du, dv, wobs, base_u, base_v):
    n = len(ya)
    if n < 2:
        return base_u.copy(), base_v.copy()

    pu = ndi.map_coordinates(base_u, [ya, xa], order=1, mode='nearest')
    pv = ndi.map_coordinates(base_v, [ya, xa], order=1, mode='nearest')
    rr = np.hypot(du - pu, dv - pv)
    med = float(np.median(rr))
    sc = max(0.30, 1.4826 * med)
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
    www = (w * (1 - fy) * (1 - fx), w * (1 - fy) * fx,
           w * fy * (1 - fx), w * fy * fx)
    for yy, xx, ww in zip(ys, xs, www):
        np.add.at(WT, (yy, xx), ww)
        np.add.at(SU, (yy, xx), ww * du)
        np.add.at(SV, (yy, xx), ww * dv)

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


def _final_fit(my, mx, du, dv, wobs, P, Q):
    n = len(my)
    if n < 8:
        return _fallback(P, Q)

    rx = mx - 63.5
    ry = my - 63.5
    r = np.hypot(rx, ry)
    nloc = int(np.count_nonzero(r < 50.0))
    h = np.sqrt(60000.0 / max(nloc, 1))
    h = float(np.clip(h, 10.5, 42.0))
    rmax = min(3.3 * h, 62.0)
    sel = r < rmax
    if np.count_nonzero(sel) < 10:
        sel = np.ones(n, bool)

    x = rx[sel] / h
    y = ry[sel] / h
    D = np.column_stack([du[sel], dv[sel]])
    rr = r[sel]
    w0 = np.exp(-0.5 * (rr / h) ** 2) * np.clip(wobs[sel], 0.02, 12.0)
    if w0.sum() < 1e-10:
        return _fallback(P, Q)

    neff = float((w0.sum() ** 2) / max((w0 * w0).sum(), 1e-12))
    if neff < 9.5:
        X = np.column_stack([np.ones(len(x)), x, y])
        pen = np.array([0.0, 1e-4, 1e-4])
        quad = False
    elif neff < 15.0:
        X = np.column_stack([np.ones(len(x)), x, y, x * x, x * y, y * y])
        pen = np.array([0.0, 2e-4, 2e-4, 2e-2, 2e-2, 2e-2])
        quad = True
    else:
        X = np.column_stack([np.ones(len(x)), x, y, x * x, x * y, y * y])
        pen = np.array([0.0, 1e-4, 1e-4, 1.5e-3, 1.5e-3, 1.5e-3])
        quad = True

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
        rr2 = np.hypot(err[:, 0], err[:, 1])
        med = float(np.median(rr2))
        sc = max(0.20, 1.4826 * med)
        rob = 1.0 / (1.0 + (rr2 / (2.0 * sc)) ** 2)
        w = w0 * rob

    if coef is None or not np.all(np.isfinite(coef)):
        return _fallback(P, Q)

    if quad and coef.shape[0] >= 6:
        cmean = 8.25 / (h * h)
        u = float(coef[0, 0] + (coef[3, 0] + coef[5, 0]) * cmean)
        v = float(coef[0, 1] + (coef[3, 1] + coef[5, 1]) * cmean)
    else:
        u = float(coef[0, 0])
        v = float(coef[0, 1])
    if not np.isfinite(u) or not np.isfinite(v):
        return _fallback(P, Q)
    return u, v


def estimate(A, B, G):
    P = _prep(A, G)
    Q = _prep(B, G)
    ya, xa, wa = _detect(P)
    yb, xb, wb = _detect(Q)
    if len(ya) < 4 or len(yb) < 4:
        return _fallback(P, Q)

    U, V = _coarse(P, Q)

    m1 = _soft_match(ya, xa, wa, yb, xb, wb, U, V, 3.2, 1.30)
    if len(m1[0]) < 4:
        return _fallback(P, Q)
    U, V = _refine_field(m1[0], m1[1], m1[2], m1[3], m1[4], U, V)

    m2 = _soft_match(ya, xa, wa, yb, xb, wb, U, V, 2.7, 1.00)
    if len(m2[0]) >= max(5, len(m1[0]) // 4):
        U, V = _refine_field(m2[0], m2[1], m2[2], m2[3], m2[4], U, V)
        m3 = _soft_match(ya, xa, wa, yb, xb, wb, U, V, 2.35, 0.85)
        if len(m3[0]) >= max(10, len(m2[0]) // 3):
            m = m3
        else:
            m = m2
    else:
        m = m1

    return _final_fit(m[0], m[1], m[2], m[3], m[4], P, Q)
