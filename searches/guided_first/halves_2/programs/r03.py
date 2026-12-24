import numpy as np
from scipy import ndimage as ndi
from scipy import signal


def _prep(I, G):
    R = np.asarray(I, float) - np.asarray(G, float)
    R -= np.median(R)
    M = ndi.gaussian_filter(R, 0.9, mode='nearest') - ndi.gaussian_filter(R, 2.8, mode='nearest')
    q50, q25 = np.percentile(M, [50.0, 25.0])
    sig = (q50 - q25) / 0.67448975
    if not np.isfinite(sig) or sig < 1e-8:
        sig = 1.4826 * float(np.median(np.abs(M - q50)))
    if not np.isfinite(sig) or sig < 1e-8:
        sig = float(np.std(M)) + 1e-8
    return M / sig


def _detect(M, thr=1.9):
    mx = ndi.maximum_filter(M, size=3, mode='nearest')
    mask = (M >= mx) & (M > thr)
    mask[:4, :] = False
    mask[-4:, :] = False
    mask[:, :4] = False
    mask[:, -4:] = False
    ys, xs = np.nonzero(mask)
    if len(ys) < 12:
        mask = (M >= mx) & (M > 1.25)
        mask[:4, :] = False
        mask[-4:, :] = False
        mask[:, :4] = False
        mask[:, -4:] = False
        ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)

    c = M[ys, xs]
    l = M[ys, xs - 1]
    r = M[ys, xs + 1]
    u = M[ys - 1, xs]
    d = M[ys + 1, xs]

    dx = np.zeros_like(c)
    den = l - 2.0 * c + r
    ok = den < -1e-9
    dx[ok] = 0.5 * (l[ok] - r[ok]) / den[ok]
    dx = np.clip(dx, -0.6, 0.6)

    dy = np.zeros_like(c)
    den = u - 2.0 * c + d
    ok = den < -1e-9
    dy[ok] = 0.5 * (u[ok] - d[ok]) / den[ok]
    dy = np.clip(dy, -0.6, 0.6)

    return ys.astype(float) + dy, xs.astype(float) + dx, c


def _subpeak(C, eps=1e-12):
    j, i = np.unravel_index(np.argmax(C), C.shape)
    pk = float(C[j, i])
    dx = 0.0
    dy = 0.0
    if 0 < i < C.shape[1] - 1:
        den = C[j, i - 1] - 2.0 * C[j, i] + C[j, i + 1]
        if den < -eps:
            dx = float(np.clip(0.5 * (C[j, i - 1] - C[j, i + 1]) / den, -0.65, 0.65))
    if 0 < j < C.shape[0] - 1:
        den = C[j - 1, i] - 2.0 * C[j, i] + C[j + 1, i]
        if den < -eps:
            dy = float(np.clip(0.5 * (C[j - 1, i] - C[j + 1, i]) / den, -0.65, 0.65))
    return j, i, dy, dx, pk


def _coarse(P, Q):
    int_centers = np.array([24, 44, 64, 84, 104], int)
    centers = int_centers.astype(float) - 0.5
    w = 32
    R = 8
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

    for jj, cy in enumerate(int_centers):
        for ii, cx in enumerate(int_centers):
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
            if not np.isfinite(conf) or conf < 0.08:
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


def _match(ya, xa, yb, xb, field_u, field_v, R):
    na = len(ya)
    nb = len(yb)
    if na == 0 or nb == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0)

    pu = ndi.map_coordinates(field_u, [ya, xa], order=1, mode='nearest')
    pv = ndi.map_coordinates(field_v, [ya, xa], order=1, mode='nearest')
    py = ya + pv
    px = xa + pu

    cell = 3.0
    buckets = {}
    for bi in range(nb):
        key = (int(np.floor(yb[bi] / cell)), int(np.floor(xb[bi] / cell)))
        buckets.setdefault(key, []).append(bi)

    R2 = R * R
    cand = []
    for ai in range(na):
        y0 = py[ai]
        x0 = px[ai]
        if not np.isfinite(y0) or not np.isfinite(x0):
            continue
        if y0 < -R or y0 > 127 + R or x0 < -R or x0 > 127 + R:
            continue
        cy = int(np.floor(y0 / cell))
        cx = int(np.floor(x0 / cell))
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                lst = buckets.get((cy + oy, cx + ox))
                if lst is None:
                    continue
                for bi in lst:
                    ddx = xb[bi] - x0
                    ddy = yb[bi] - y0
                    d2 = ddx * ddx + ddy * ddy
                    if d2 <= R2:
                        cand.append((d2, ai, bi))

    if not cand:
        return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0)
    cand.sort()
    usedA = np.zeros(na, bool)
    usedB = np.zeros(nb, bool)
    ox = []
    oy = []
    du = []
    dv = []
    for _, ai, bi in cand:
        if usedA[ai] or usedB[bi]:
            continue
        usedA[ai] = True
        usedB[bi] = True
        ox.append(xa[ai])
        oy.append(ya[ai])
        du.append(xb[bi] - xa[ai])
        dv.append(yb[bi] - ya[ai])
    return np.array(oy), np.array(ox), np.array(du), np.array(dv)


def _refine_field(my, mx, du, dv, base_u, base_v):
    n = len(my)
    if n < 1:
        return base_u.copy(), base_v.copy()
    dens = n / (128.0 * 128.0)
    sig = np.sqrt(20.0 / (2.0 * np.pi * max(dens, 1e-8)))
    sig = float(np.clip(sig, 6.0, 23.0))

    iy = np.clip(np.rint(my).astype(int), 0, 127)
    ix = np.clip(np.rint(mx).astype(int), 0, 127)
    wbase = np.ones(n, float)
    U = base_u.copy()
    V = base_v.copy()

    for it in range(2):
        wt = np.zeros((128, 128), float)
        su = np.zeros((128, 128), float)
        sv = np.zeros((128, 128), float)
        np.add.at(wt, (iy, ix), wbase)
        np.add.at(su, (iy, ix), wbase * du)
        np.add.at(sv, (iy, ix), wbase * dv)
        den = ndi.gaussian_filter(wt, sig, mode='nearest')
        nu = ndi.gaussian_filter(su, sig, mode='nearest')
        nv = ndi.gaussian_filter(sv, sig, mode='nearest')
        eps = 1e-5
        U = (nu + eps * base_u) / (den + eps)
        V = (nv + eps * base_v) / (den + eps)

        if it == 0:
            fu = ndi.map_coordinates(U, [my, mx], order=1, mode='nearest')
            fv = ndi.map_coordinates(V, [my, mx], order=1, mode='nearest')
            rr = np.hypot(du - fu, dv - fv)
            sc = max(0.35, 1.4826 * float(np.median(rr)))
            wbase = 1.0 / (1.0 + (rr / (2.0 * sc)) ** 2)
    return U, V


def _fallback(P, Q):
    w = 48
    R = 8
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


def _final_fit(my, mx, du, dv, P, Q):
    n = len(my)
    if n < 12:
        return _fallback(P, Q)

    rx = mx - 63.5
    ry = my - 63.5
    r = np.hypot(rx, ry)
    nloc = int(np.count_nonzero(r < 50.0))
    h = np.sqrt(60000.0 / max(nloc, 1))
    h = float(np.clip(h, 9.5, 36.0))
    rmax = min(3.3 * h, 60.0)
    sel = r < rmax
    if np.count_nonzero(sel) < 12:
        sel = np.ones(n, bool)
    x = rx[sel] / h
    y = ry[sel] / h
    D = np.column_stack([du[sel], dv[sel]])
    rr = r[sel]
    w0 = np.exp(-0.5 * (rr / h) ** 2)
    if w0.sum() < 1e-10:
        return _fallback(P, Q)

    neff = float((w0.sum() ** 2) / max((w0 * w0).sum(), 1e-12))
    if neff < 8.0:
        X = np.column_stack([np.ones(len(x)), x, y])
        pen = np.array([0.0, 1e-4, 1e-4])
        quad = False
    elif neff < 14.0:
        X = np.column_stack([np.ones(len(x)), x, y, x * x, x * y, y * y])
        pen = np.array([0.0, 2e-4, 2e-4, 2e-2, 2e-2, 2e-2])
        quad = True
    else:
        X = np.column_stack([np.ones(len(x)), x, y, x * x, x * y, y * y])
        pen = np.array([0.0, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3])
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
        sc = max(0.22, 1.4826 * med)
        rob = 1.0 / (1.0 + (rr2 / (2.0 * sc)) ** 2)
        w = w0 * rob

    if not np.all(np.isfinite(coef)):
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
    ya, xa, _ = _detect(P)
    yb, xb, _ = _detect(Q)
    if len(ya) == 0 or len(yb) == 0:
        return _fallback(P, Q)

    U0, V0 = _coarse(P, Q)
    my1, mx1, du1, dv1 = _match(ya, xa, yb, xb, U0, V0, 2.15)
    if len(my1) < 6:
        return _fallback(P, Q)

    U1, V1 = _refine_field(my1, mx1, du1, dv1, U0, V0)
    my2, mx2, du2, dv2 = _match(ya, xa, yb, xb, U1, V1, 2.35)
    if len(my2) >= max(12, len(my1) // 3):
        return _final_fit(my2, mx2, du2, dv2, P, Q)
    return _final_fit(my1, mx1, du1, dv1, P, Q)
