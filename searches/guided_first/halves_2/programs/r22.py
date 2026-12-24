import numpy as np
from scipy import ndimage as ndi
from scipy import signal
from scipy.optimize import linear_sum_assignment
from numpy.lib.stride_tricks import sliding_window_view

_XY = [(x, y) for y in (-1.0, 0.0, 1.0) for x in (-1.0, 0.0, 1.0)]
_M9 = np.array([[1.0, x, y, x * x, x * y, y * y] for x, y in _XY], float)
_PINV9 = np.linalg.pinv(_M9)

_P7 = np.arange(7, dtype=float) - 3.0
_G7 = np.exp(-0.5 * (_P7 / 1.9) ** 2)
_W7 = _G7[:, None] * _G7[None, :]
_SW7 = float(_W7.sum())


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
                off = -np.linalg.solve(
                    np.array([[hxx, hxy], [hxy, hyy]], float),
                    np.array([coef[1], coef[2]], float))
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
    M = (ndi.gaussian_filter(R, 0.88, mode='nearest')
         - ndi.gaussian_filter(R, 2.60, mode='nearest'))
    q25, q50 = np.percentile(M, [25.0, 50.0])
    sig = (q50 - q25) / 0.67448975
    if (not np.isfinite(sig)) or sig < 1e-8:
        sig = 1.4826 * float(np.median(np.abs(M - q50)))
    if (not np.isfinite(sig)) or sig < 1e-8:
        sig = float(np.std(M)) + 1e-8
    M = M / sig
    P = np.minimum(np.maximum(M - 0.15, 0.0), 8.0)
    return M, P


def _probe_scale(P, Q, centers, w, R=9):
    h = w // 2
    sigma = 0.28 * w
    g = np.arange(w, dtype=float) - (w - 1) / 2.0
    w1 = np.exp(-0.5 * (g / sigma) ** 2)
    W = w1[:, None] * w1[None, :]
    SW = float(W.sum())

    bm = ndi.gaussian_filter(Q, sigma, mode='nearest')
    b2 = ndi.gaussian_filter(Q * Q, sigma, mode='nearest')
    dg = np.arange(-R, R + 1, dtype=float)
    DY, DX = np.meshgrid(dg, dg, indexing='ij')

    out = []
    for cy, cx in centers:
        y0a, x0a = cy - h, cx - h
        y1a, x1a = cy + h, cx + h
        y0b, x0b = cy - h - R, cx - h - R
        y1b, x1b = cy + h + R, cx + h + R
        if y0b < 0 or x0b < 0 or y1b > 128 or x1b > 128:
            continue
        A = P[y0a:y1a, x0a:x1a]
        if A.shape != (w, w):
            continue
        ma = float((W * A).sum() / SW)
        Ac0 = A - ma
        vAsum = float((W * Ac0 * Ac0).sum())
        if vAsum < 1e-7:
            continue
        vAw = vAsum / SW
        Ac = Ac0 * W
        Breg = Q[y0b:y1b, x0b:x1b]
        num = signal.fftconvolve(Breg, Ac[::-1, ::-1], mode='valid')
        if num.shape != (2 * R + 1, 2 * R + 1):
            continue

        yy = (cy - 0.5) + DY
        xx = (cx - 0.5) + DX
        bms = ndi.map_coordinates(bm, [yy.ravel(), xx.ravel()],
                                  order=1, mode='nearest').reshape(num.shape)
        b2s = ndi.map_coordinates(b2, [yy.ravel(), xx.ravel()],
                                  order=1, mode='nearest').reshape(num.shape)
        vBw = np.maximum(b2s - bms * bms, 0.0)
        C = num / (SW * np.sqrt(np.maximum(vAw * vBw, 1e-12)) + 1e-12)

        oy, ox, pk, edge = _peak2d(C)
        if edge or not np.isfinite(pk) or pk < 0.045:
            continue
        j, i = np.unravel_index(np.argmax(C), C.shape)
        dx = float(np.clip((i - R) + ox, -8.8, 8.8))
        dy = float(np.clip((j - R) + oy, -8.8, 8.8))
        info = float(np.clip(vAsum, 0.0, 3200.0)) * max(float(pk), 0.0) ** 2
        if info > 1e-8:
            out.append((float(cy - 0.5), float(cx - 0.5), dx, dy, info))
    return out


def _cprobe(X, Y, w, R=9):
    cy = 64
    cx = 64
    h = w // 2
    sigma = 0.28 * w
    g = np.arange(w, dtype=float) - (w - 1) / 2.0
    w1 = np.exp(-0.5 * (g / sigma) ** 2)
    W = w1[:, None] * w1[None, :]
    SW = float(W.sum())

    y0a, x0a = cy - h, cx - h
    y1a, x1a = cy + h, cx + h
    y0b, x0b = cy - h - R, cx - h - R
    y1b, x1b = cy + h + R, cx + h + R
    if y0b < 0 or x0b < 0 or y1b > 128 or x1b > 128:
        return None
    A = X[y0a:y1a, x0a:x1a]
    if A.shape != (w, w):
        return None
    ma = float((W * A).sum() / SW)
    Ac0 = A - ma
    vAsum = float((W * Ac0 * Ac0).sum())
    if vAsum < 1e-9:
        return None
    vAw = vAsum / SW
    Ac = Ac0 * W
    Breg = Y[y0b:y1b, x0b:x1b]

    num = signal.fftconvolve(Breg, Ac[::-1, ::-1], mode='valid')
    if num.shape != (2 * R + 1, 2 * R + 1):
        return None

    bm = ndi.gaussian_filter(Y, sigma, mode='nearest')
    b2 = ndi.gaussian_filter(Y * Y, sigma, mode='nearest')
    dg = np.arange(-R, R + 1, dtype=float)
    DY, DX = np.meshgrid(dg, dg, indexing='ij')
    yy = (cy - 0.5) + DY
    xx = (cx - 0.5) + DX
    bms = ndi.map_coordinates(bm, [yy.ravel(), xx.ravel()],
                              order=1, mode='nearest').reshape(num.shape)
    b2s = ndi.map_coordinates(b2, [yy.ravel(), xx.ravel()],
                              order=1, mode='nearest').reshape(num.shape)
    vBw = np.maximum(b2s - bms * bms, 0.0)
    C = num / (SW * np.sqrt(np.maximum(vAw * vBw, 1e-12)) + 1e-12)

    oy, ox, pk, edge = _peak2d(C)
    if edge or (not np.isfinite(pk)) or pk < 0.055:
        return None
    j, i = np.unravel_index(np.argmax(C), C.shape)
    dx = float(np.clip((i - R) + ox, -8.8, 8.8))
    dy = float(np.clip((j - R) + oy, -8.8, 8.8))

    mask = np.ones(C.shape, bool)
    j0, j1 = max(0, j - 2), min(C.shape[0], j + 3)
    i0, i1 = max(0, i - 2), min(C.shape[1], i + 3)
    mask[j0:j1, i0:i1] = False
    second = float(C[mask].max()) if np.any(mask) else -1.0
    uniq = float(pk - second)
    if (not np.isfinite(dx)) or (not np.isfinite(dy)):
        return None
    return dx, dy, float(pk), uniq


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
        score = ca * np.exp(-0.5 * ((xa - 63.5) ** 2 + (ya - 63.5) ** 2) / (43.0 ** 2))
        idx = np.argsort(-score)[:limit]
        ya, xa, ca = ya[idx], xa[idx], ca[idx]
    return ya, xa, ca


def _node_field(ya, xa, du, dv, w, sigma=9.5):
    WT = np.zeros((128, 128), float)
    SU = np.zeros((128, 128), float)
    SV = np.zeros((128, 128), float)
    sw = float(np.sum(w))
    if sw < 1e-12:
        return np.zeros((128, 128), float), np.zeros((128, 128), float)
    iy = np.clip(np.rint(ya).astype(int), 0, 127)
    ix = np.clip(np.rint(xa).astype(int), 0, 127)
    np.add.at(WT, (iy, ix), w)
    np.add.at(SU, (iy, ix), w * du)
    np.add.at(SV, (iy, ix), w * dv)
    mu = float(np.sum(w * du) / sw)
    mv = float(np.sum(w * dv) / sw)
    gw = ndi.gaussian_filter(WT, sigma, mode='nearest')
    gu = ndi.gaussian_filter(SU, sigma, mode='nearest')
    gv = ndi.gaussian_filter(SV, sigma, mode='nearest')
    eps = 1e-4
    return (gu + eps * mu) / (gw + eps), (gv + eps * mv) / (gw + eps)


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

    M = np.concatenate([cost, np.full((na, na), g2, float)], axis=1)
    rows, cols = linear_sum_assignment(M)
    sel = cols < nb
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
    return (np.clip(baseU + gu / (gw + eps), -8.6, 8.6),
            np.clip(baseV + gv / (gw + eps), -8.6, 8.6))


def _template_match(P, Q, iy, ix, by, bx, R=2):
    h = 3
    if iy - h < 0 or ix - h < 0 or iy + h >= 128 or ix + h >= 128:
        return None
    if by - h - R < 0 or bx - h - R < 0 or by + h + R >= 128 or bx + h + R >= 128:
        return None
    A = P[iy - h:iy + h + 1, ix - h:ix + h + 1]
    Breg = Q[by - h - R:by + h + R + 1, bx - h - R:bx + h + R + 1]
    if A.shape != (7, 7) or Breg.shape != (7 + 2 * R, 7 + 2 * R):
        return None
    ma = float((_W7 * A).sum() / _SW7)
    Ac = A - ma
    varA = float((_W7 * Ac * Ac).sum() / _SW7)
    if varA < 1e-8:
        return None

    V = sliding_window_view(Breg, (7, 7))
    bm = np.sum(V * _W7, axis=(-2, -1)) / _SW7
    b2 = np.sum(V * V * _W7, axis=(-2, -1)) / _SW7
    bvar = np.maximum(b2 - bm * bm, 0.0)
    num = np.sum(V * (_W7 * Ac), axis=(-2, -1)) / _SW7
    C = num / np.sqrt(np.maximum(varA * bvar, 1e-14))
    C = np.where(bvar > 1e-8, C, 0.0)

    oy, ox, pk, edge = _peak2d(C)
    if edge or (not np.isfinite(pk)):
        return None
    j, i = np.unravel_index(np.argmax(C), C.shape)
    dxc = (i - R) + ox
    dyc = (j - R) + oy
    return float(bx + dxc - ix), float(by + dyc - iy), float(pk)


def _basis(x, y, deg):
    if deg == 0:
        return np.ones((len(x), 1), float)
    if deg == 1:
        return np.column_stack([np.ones(len(x)), x, y])
    return np.column_stack([np.ones(len(x)), x, y, x * x, x * y, y * y])


def _fit_probe(rx, ry, du, dv, wob, h, deg, seed):
    r = np.hypot(rx, ry)
    rmax = min(2.85 * h, 61.0)
    sel = r < rmax
    if np.count_nonzero(sel) < (2 if deg == 0 else 4):
        return None
    x = rx[sel] / h
    y = ry[sel] / h
    X = _basis(x, y, deg)
    D = np.column_stack([du[sel], dv[sel]])
    base = np.exp(-0.5 * (r[sel] / h) ** 2) * wob[sel]
    if base.sum() < 1e-9:
        return None
    nb = X.shape[1]
    pen = np.zeros(nb, float)
    if deg >= 1:
        pen[1:3] = 4e-4
    if deg >= 2:
        pen[3:6] = 6e-3
    coef = np.zeros((nb, 2), float)
    coef[0, 0] = float(seed[0])
    coef[0, 1] = float(seed[1])

    for _ in range(6):
        err = X @ coef - D
        ee = np.hypot(err[:, 0], err[:, 1])
        sc = max(0.18, 1.4826 * float(np.median(ee)))
        rob = 1.0 / (1.0 + (ee / (2.45 * sc)) ** 2)
        w = base * rob
        sw = max(float(w.sum()), 1e-12)
        A = X.T @ (X * w[:, None]) + np.diag(pen * sw)
        A += np.eye(nb) * (1e-8 * float(np.trace(A)) / nb + 1e-11)
        rhs = X.T @ (w[:, None] * D)
        try:
            coef = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(A, rhs, rcond=None)[0]
        if not np.all(np.isfinite(coef)):
            return None

    err = X @ coef - D
    ee = np.hypot(err[:, 0], err[:, 1])
    sc = max(0.16, 1.4826 * float(np.median(ee)))
    rob = 1.0 / (1.0 + (ee / (2.45 * sc)) ** 2)
    w = base * rob
    sw = float(w.sum())
    if sw < 1e-10:
        return None
    neff = sw * sw / max(float((w * w).sum()), 1e-12)
    if neff < (nb * 0.65 + 1.2):
        return None
    A = X.T @ (X * w[:, None]) + np.diag(pen * sw)
    A += np.eye(nb) * (1e-9 * float(np.trace(A)) / nb + 1e-12)
    try:
        Ainv = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return None
    hv = w * np.einsum('ij,jk,ik->i', X, Ainv, X)
    hv = np.clip(hv, 0.0, 0.93)
    loo = ee / np.maximum(1.0 - hv, 1e-3)
    score = float(np.sum(w * loo * loo) / sw)
    if not np.isfinite(score):
        return None
    u = float(coef[0, 0])
    v = float(coef[0, 1])
    if deg == 2:
        cm = 8.25 / (h * h)
        u += float((coef[3, 0] + coef[5, 0]) * cm)
        v += float((coef[3, 1] + coef[5, 1]) * cm)
    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 9.6 or abs(v) > 9.6:
        return None
    return score, u, v


def _fit_track(rx, ry, du, dv, wob, h, deg, seed):
    r = np.hypot(rx, ry)
    rmax = min(2.85 * h, 61.0)
    sel = r < rmax
    if np.count_nonzero(sel) < (3 if deg == 0 else 5):
        return None
    x = rx[sel] / h
    y = ry[sel] / h
    X = _basis(x, y, deg)
    D = np.column_stack([du[sel], dv[sel]])
    base = np.exp(-0.5 * (r[sel] / h) ** 2) * wob[sel]
    if base.sum() < 1e-9:
        return None
    nb = X.shape[1]
    pen = np.zeros(nb, float)
    if deg >= 1:
        pen[1:3] = 4e-4
    if deg >= 2:
        pen[3:6] = 6e-3
    coef = np.zeros((nb, 2), float)
    coef[0, 0] = float(seed[0])
    coef[0, 1] = float(seed[1])
    cut = 1.35

    for _ in range(5):
        err = X @ coef - D
        ee = np.hypot(err[:, 0], err[:, 1])
        rob = np.where(ee <= cut, 1.0, cut / np.maximum(ee, 1e-9))
        w = base * rob
        sw = max(float(w.sum()), 1e-12)
        A = X.T @ (X * w[:, None]) + np.diag(pen * sw)
        A += np.eye(nb) * (1e-8 * float(np.trace(A)) / nb + 1e-11)
        rhs = X.T @ (w[:, None] * D)
        try:
            coef = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(A, rhs, rcond=None)[0]
        if not np.all(np.isfinite(coef)):
            return None

    err = X @ coef - D
    ee = np.hypot(err[:, 0], err[:, 1])
    rob = np.where(ee <= cut, 1.0, cut / np.maximum(ee, 1e-9))
    w = base * rob
    sw = float(w.sum())
    if sw < 1e-10:
        return None
    neff = sw * sw / max(float((w * w).sum()), 1e-12)
    if neff < (nb * 0.80 + 1.8):
        return None
    A = X.T @ (X * w[:, None]) + np.diag(pen * sw)
    A += np.eye(nb) * (1e-9 * float(np.trace(A)) / nb + 1e-12)
    try:
        Ainv = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return None
    hv = w * np.einsum('ij,jk,ik->i', X, Ainv, X)
    hv = np.clip(hv, 0.0, 0.93)
    loo = ee / np.maximum(1.0 - hv, 1e-3)
    score = float(np.sum(w * loo * loo) / sw)
    if not np.isfinite(score):
        return None
    u = float(coef[0, 0])
    v = float(coef[0, 1])
    if deg == 2:
        cm = 8.25 / (h * h)
        u += float((coef[3, 0] + coef[5, 0]) * cm)
        v += float((coef[3, 1] + coef[5, 1]) * cm)
    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 9.6 or abs(v) > 9.6:
        return None
    return score, u, v


def _avg_seeds(rx, ry, du, dv, wob):
    r = np.hypot(rx, ry)
    seeds = []
    for rad in (13.0, 23.0, 40.0, 62.0):
        sel = r < rad
        if np.any(sel):
            ww = wob[sel] * np.exp(-0.5 * (r[sel] / max(rad * 0.75, 7.0)) ** 2)
            sw = float(ww.sum())
            if sw > 1e-12:
                seeds.append((float((ww * du[sel]).sum() / sw),
                              float((ww * dv[sel]).sum() / sw)))
    if not seeds:
        sw = max(float(wob.sum()), 1e-12)
        seeds.append((float((wob * du).sum() / sw), float((wob * dv).sum() / sw)))
    uniq = []
    for s in seeds:
        ok = True
        for q in uniq:
            if (s[0] - q[0]) ** 2 + (s[1] - q[1]) ** 2 < 0.14 ** 2:
                ok = False
                break
        if ok:
            uniq.append(s)
        if len(uniq) >= 3:
            break
    return uniq


def _mode_seeds(rx, ry, du, dv, wob):
    r = np.hypot(rx, ry)
    seeds = []
    central = np.where(r < 6.0)[0]
    if len(central):
        order = central[np.argsort(-wob[central])]
        for idx in order[:2]:
            seeds.append((du[idx], dv[idx]))
    near = r < 23.0
    if np.any(near):
        ww = wob[near]
        seeds.append((float((ww * du[near]).sum() / ww.sum()),
                      float((ww * dv[near]).sum() / ww.sum())))
    wide = r < 38.0
    if np.any(wide):
        ww = wob[wide] * np.exp(-0.5 * (r[wide] / 28.0) ** 2)
        seeds.append((float((ww * du[wide]).sum() / ww.sum()),
                      float((ww * dv[wide]).sum() / ww.sum())))
    if not seeds:
        sw = max(float(wob.sum()), 1e-12)
        seeds.append((float((wob * du).sum() / sw),
                      float((wob * dv).sum() / sw)))
    uniq = []
    for s in seeds:
        ok = True
        for q in uniq:
            if (s[0] - q[0]) ** 2 + (s[1] - q[1]) ** 2 < 0.20 ** 2:
                ok = False
                break
        if ok:
            uniq.append(s)
        if len(uniq) >= 3:
            break
    return uniq


def _fallback(P, Q):
    for w in (52, 40, 30, 20):
        got = _probe_scale(P, Q, [(64, 64)], w, R=10)
        if got:
            return float(got[0][2]), float(got[0][3])
    return 0.0, 0.0


def _combine_fits(fits):
    if not fits:
        return None
    fits.sort(key=lambda z: z[0])
    s0, u0, v0, h0, d0 = fits[0]
    us = [u0]
    vs = [v0]
    ws = [1.0]
    tol = max(0.010, 0.16 * max(s0, 1e-4))
    for sc, uu, vv, hh, dd in fits[1:]:
        if sc <= s0 + 1.8 * tol and (uu - u0) ** 2 + (vv - v0) ** 2 < 0.50 ** 2:
            ww = float(np.exp(-(sc - s0) / tol))
            us.append(uu)
            vs.append(vv)
            ws.append(ww)
    wsum = float(np.sum(ws))
    return (float(np.sum(np.array(ws) * np.array(us)) / wsum),
            float(np.sum(np.array(ws) * np.array(vs)) / wsum))


def _particle_cells(ya, xa, du, dv, ca, cb):
    if len(ya) < 4:
        return [], [], [], [], []
    rx = xa - 63.5
    ry = ya - 63.5
    keep = (rx * rx + ry * ry) < 56.0 * 56.0
    if np.count_nonzero(keep) < 4:
        return [], [], [], [], []
    ya, xa = ya[keep], xa[keep]
    du, dv = du[keep], dv[keep]
    ca, cb = ca[keep], cb[keep]

    amp = np.clip(np.sqrt(np.maximum(ca, 0.2) * np.maximum(cb, 0.2)) / 2.0,
                  0.35, 2.5)
    cell = 8.0
    ix = np.floor((xa - 63.5 + 4.0) / cell).astype(int)
    iy = np.floor((ya - 63.5 + 4.0) / cell).astype(int)
    key = (iy + 32) * 128 + (ix + 32)
    uniq = np.unique(key)

    oy, ox, od, oe, ow = [], [], [], [], []
    for k in uniq:
        idx = np.where(key == k)[0]
        n = len(idx)
        sw = float(amp[idx].sum())
        if sw < 1e-8:
            continue
        am = sw / n
        wt = min(1.6, 0.50 * np.sqrt(float(n)) * min(float(am), 1.8))
        wt = max(wt, 0.12)
        oy.append(float((ya[idx] * amp[idx]).sum() / sw))
        ox.append(float((xa[idx] * amp[idx]).sum() / sw))
        od.append(float((du[idx] * amp[idx]).sum() / sw))
        oe.append(float((dv[idx] * amp[idx]).sum() / sw))
        ow.append(wt)
    return oy, ox, od, oe, ow


def _pooled_estimate(pya, pxa, pdu, pdv, pw, mya, mxa, mdu, mdv, mca, mcb,
                     P, Q, five):
    cya, cxa, cdu, cdv, cw = _particle_cells(mya, mxa, mdu, mdv, mca, mcb)
    if len(cya) > 0:
        ya_all = np.concatenate([pya, np.asarray(cya, float)])
        xa_all = np.concatenate([pxa, np.asarray(cxa, float)])
        du_all = np.concatenate([pdu, np.asarray(cdu, float)])
        dv_all = np.concatenate([pdv, np.asarray(cdv, float)])
        wob_all = np.concatenate([pw, np.asarray(cw, float)])
    else:
        ya_all, xa_all, du_all, dv_all, wob_all = pya, pxa, pdu, pdv, pw

    rx = xa_all - 63.5
    ry = ya_all - 63.5
    seeds = _mode_seeds(rx, ry, du_all, dv_all, wob_all)
    if five:
        params = [(18, 0), (24, 1), (34, 1), (46, 1), (30, 2), (42, 2), (54, 2)]
    else:
        params = [(16, 0), (20, 1), (30, 1), (40, 1), (24, 2), (34, 2), (46, 2)]
    fits = []
    for h, deg in params:
        best = None
        for seed in seeds:
            res = _fit_probe(rx, ry, du_all, dv_all, wob_all, float(h), deg, seed)
            if res is not None and (best is None or res[0] < best[0]):
                best = res
        if best is not None:
            fits.append((best[0], best[1], best[2], h, deg))
    got = _combine_fits(fits)
    if got is None:
        return _fallback(P, Q)
    return got


def _central_consensus(A, B, G):
    R = np.asarray(A, float) - np.asarray(G, float)
    RB = np.asarray(B, float) - np.asarray(G, float)
    R -= np.median(R)
    RB -= np.median(RB)

    RA = np.asarray(A, float)
    RBraw = np.asarray(B, float)
    RA = RA - np.median(RA)
    RBraw = RBraw - np.median(RBraw)

    S = [(R, RB, 1), (ndi.gaussian_filter(R, 0.70, mode='nearest'),
                     ndi.gaussian_filter(RB, 0.70, mode='nearest'), 2),
         (ndi.gaussian_filter(R, 0.90, mode='nearest')
          - ndi.gaussian_filter(R, 2.50, mode='nearest'),
          ndi.gaussian_filter(RB, 0.90, mode='nearest')
          - ndi.gaussian_filter(RB, 2.50, mode='nearest'), 3),
         (RA, RBraw, 4)]

    items = []
    for X, Y, sid in S:
        bg = (sid != 4)
        for w in (44, 36, 28, 22):
            r = _cprobe(X, Y, w, R=9)
            if r is None:
                continue
            u, v, pk, unq = r
            if pk < 0.075 or unq < 0.012:
                continue
            wt = max(pk, 0.0) ** 2 * (0.02 + max(unq, 0.0)) * (0.55 + 0.45 * w / 44.0)
            items.append((u, v, pk, unq, w, sid, bg, wt))
    if len(items) < 4:
        return None

    total_w = sum(z[7] for z in items) + 1e-12

    def find(rad, strict):
        best = None
        n = len(items)
        for a in range(n):
            u0, v0 = items[a][0], items[a][1]
            mem = []
            for b in range(n):
                z = items[b]
                if (z[0] - u0) ** 2 + (z[1] - v0) ** 2 <= rad * rad:
                    mem.append(z)
            if len(mem) < 4:
                continue
            ws = sum(z[7] for z in mem) + 1e-12
            uc = sum(z[7] * z[0] for z in mem) / ws
            vc = sum(z[7] * z[1] for z in mem) / ws
            mem2 = [z for z in mem
                    if (z[0] - uc) ** 2 + (z[1] - vc) ** 2 <= rad * rad]
            if len(mem2) < 4:
                continue
            ws = sum(z[7] for z in mem2) + 1e-12
            uc = sum(z[7] * z[0] for z in mem2) / ws
            vc = sum(z[7] * z[1] for z in mem2) / ws
            widths = set(z[4] for z in mem2)
            srcs = set(z[5] for z in mem2 if z[6])
            bgs = [z for z in mem2 if z[6]]
            if len(widths) < 2 or max(widths) < 34 or min(widths) > 28:
                continue
            if len(bgs) < 3 or len(srcs) < 2:
                continue
            wpk = sum(z[7] * z[2] for z in mem2) / ws
            wunq = sum(z[7] * z[3] for z in mem2) / ws
            if strict:
                if len(mem2) < 5 or wpk < 0.18 or wunq < 0.040:
                    continue
            else:
                if wpk < 0.115 or wunq < 0.023:
                    continue
            if ws / total_w < (0.28 if strict else 0.18):
                continue
            score = ws * (1.0 + 0.15 * len(set(z[5] for z in mem2)))
            if best is None or score > best[0]:
                best = (score, uc, vc, len(mem2), wpk, wunq)
        return best

    got = find(0.16, True)
    if got is None:
        got = find(0.235, False)
    if got is None:
        return None
    _, u, v, nm, wpk, wunq = got
    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 9.0 or abs(v) > 9.0:
        return None
    strong = (nm >= 5 and wpk >= 0.175 and wunq >= 0.038)
    return float(u), float(v), strong


def estimate(A, B, G):
    MA, P = _prep(A, G)
    MB, Q = _prep(B, G)
    if P.sum() < 1e-8 or Q.sum() < 1e-8:
        u0, v0 = _fallback(P, Q)
        return float(np.clip(u0, -8.8, 8.8)), float(np.clip(v0, -8.8, 8.8))

    mx = ndi.maximum_filter(MA, size=3, mode='nearest')
    mask = (MA >= mx) & (MA > 1.48)
    mask[:4, :] = False
    mask[-4:, :] = False
    mask[:, :4] = False
    mask[:, -4:] = False
    nstrong = int(np.count_nonzero(mask))

    if nstrong < 55:
        wgrid = 38
        cvals = [30, 47, 64, 81, 98]
        five = True
    elif nstrong < 180:
        wgrid = 30
        cvals = [24, 40, 56, 72, 88, 104]
        five = False
    elif nstrong < 400:
        wgrid = 25
        cvals = [24, 40, 56, 72, 88, 104]
        five = False
    else:
        wgrid = 21
        cvals = [24, 40, 56, 72, 88, 104]
        five = False

    centers = [(cy, cx) for cy in cvals for cx in cvals]
    nodes = _probe_scale(P, Q, centers, wgrid, R=9)
    nodes += _probe_scale(P, Q, [(64, 64)], 18, R=9)
    if nstrong < 95:
        nodes += _probe_scale(P, Q, [(64, 47), (64, 81), (47, 64), (81, 64)],
                              24, R=9)
    if nstrong >= 320:
        nodes += _probe_scale(P, Q, [(64, 64)], 13, R=9)
    if nstrong >= 480:
        nodes += _probe_scale(P, Q, [(64, 54), (64, 74), (54, 64), (74, 64)],
                              14, R=9)

    if len(nodes) >= 4:
        pya = np.array([z[0] for z in nodes], float)
        pxa = np.array([z[1] for z in nodes], float)
        pdu = np.array([z[2] for z in nodes], float)
        pdv = np.array([z[3] for z in nodes], float)
        pw = np.array([z[4] for z in nodes], float)
        medw = float(np.median(pw))
        pw = np.clip(pw / (medw + 1e-9), 0.04, 8.0)
        U0, V0 = _node_field(pya, pxa, pdu, pdv, pw, sigma=9.5)
    else:
        u0, v0 = _fallback(P, Q)
        pya = np.array([63.5])
        pxa = np.array([63.5])
        pdu = np.array([u0])
        pdv = np.array([v0])
        pw = np.array([1.0])
        U0 = np.full((128, 128), u0, float)
        V0 = np.full((128, 128), v0, float)

    ya0, xa0, ca0 = _detect(MA)
    yb0, xb0, cb0 = _detect(MB)
    mya = mxa = mdu = mdv = mca = mcb = np.zeros(0)
    U1, V1 = U0, V0

    if len(ya0) >= 6 and len(yb0) >= 6:
        dens = max(len(ya0), 8) / 16384.0
        ya, xa, ca = _cap(ya0, xa0, ca0, 57.0, 180)
        yb, xb, cb = _cap(yb0, xb0, cb0, 67.0, 220)
        if len(ya) >= 6 and len(yb) >= 6:
            m1 = _assign(ya, xa, ca, yb, xb, cb, U0, V0, 3.70)
            if len(m1[0]) >= 5:
                U1, V1 = _prior_field(m1[0], m1[1], m1[2], m1[3],
                                      m1[4], m1[5], U0, V0, dens)
                U1 = 0.35 * U0 + 0.65 * U1
                V1 = 0.35 * V0 + 0.65 * V1
                m2 = _assign(ya, xa, ca, yb, xb, cb, U1, V1, 2.85)
                if len(m2[0]) >= max(10, len(m1[0]) // 3):
                    mya, mxa, mdu, mdv, mca, mcb = m2
                else:
                    mya, mxa, mdu, mdv, mca, mcb = m1
            else:
                U1, V1 = U0, V0

    u_pool, v_pool = _pooled_estimate(
        pya, pxa, pdu, pdv, pw,
        mya, mxa, mdu, mdv, mca, mcb,
        P, Q, five)
    if (not np.isfinite(u_pool)) or (not np.isfinite(v_pool)) or \
            abs(u_pool) > 9.2 or abs(v_pool) > 9.2:
        u_pool, v_pool = _fallback(P, Q)
    u_pool = float(np.clip(u_pool, -8.8, 8.8))
    v_pool = float(np.clip(v_pool, -8.8, 8.8))
    u, v = u_pool, v_pool

    # Template-refined matched tracks, used only when genuinely dense.
    nm = len(mya)
    cand = []
    for k in range(nm):
        r2 = (float(mxa[k]) - 63.5) ** 2 + (float(mya[k]) - 63.5) ** 2
        if r2 < 58.0 * 58.0:
            amp = np.sqrt(max(float(mca[k]), 0.20) * max(float(mcb[k]), 0.20))
            cand.append((float(amp) * np.exp(-0.5 * r2 / (48.0 * 48.0)), k))
    if len(cand) > 160:
        cand.sort(key=lambda z: -z[0])
        cand = cand[:160]
    else:
        cand.sort(key=lambda z: -z[0])

    ty, tx, tu, tv, tw, tq = [], [], [], [], [], []
    for _, k in cand:
        y = float(mya[k]); x = float(mxa[k])
        yb = y + float(mdv[k]); xb = x + float(mdu[k])
        iay = int(round(y)); iax = int(round(x))
        iby = int(round(yb)); ibx = int(round(xb))
        r1 = _template_match(P, Q, iay, iax, iby, ibx, R=2)
        if r1 is None:
            continue
        dx1, dy1, pk1 = r1
        if pk1 < 0.25:
            continue
        r2 = _template_match(Q, P, iby, ibx, iay, iax, R=2)
        if r2 is None:
            continue
        dx2, dy2, pk2 = r2
        if pk2 < 0.25:
            continue
        if np.hypot(dx1 + dx2, dy1 + dy2) > 0.55:
            continue
        dx = 0.5 * (dx1 - dx2)
        dy = 0.5 * (dy1 - dy2)
        if (not np.isfinite(dx)) or (not np.isfinite(dy)) or \
                abs(dx) > 9.2 or abs(dy) > 9.2:
            continue
        pu = ndi.map_coordinates(U1, [[y], [x]], order=1, mode='nearest')[0]
        pv = ndi.map_coordinates(V1, [[y], [x]], order=1, mode='nearest')[0]
        if np.hypot(dx - pu, dy - pv) > 1.65:
            continue
        qpk = min(float(pk1), float(pk2), 1.25)
        amp = np.sqrt(max(float(mca[k]), 0.20) * max(float(mcb[k]), 0.20))
        wt = float(np.clip(amp, 0.25, 5.0)) * qpk * qpk
        if wt <= 1e-7:
            continue
        ty.append(y); tx.append(x); tu.append(dx); tv.append(dy)
        tw.append(wt); tq.append(qpk)

    nt = len(ty)
    if nt >= 14:
        rx_t = np.asarray(tx, float) - 63.5
        ry_t = np.asarray(ty, float) - 63.5
        r2_t = rx_t * rx_t + ry_t * ry_t
        n_center = int(np.count_nonzero(r2_t < 40.0 * 40.0))
        n_near = int(np.count_nonzero(r2_t < 18.0 * 18.0))
        qarr = np.asarray(tq, float)
        qmed = float(np.median(qarr))
        qfrac = float(np.mean(qarr > 0.38))
        if n_center >= 9 and n_near >= 3 and qmed >= 0.30 and qfrac >= 0.42:
            du_t = np.asarray(tu, float)
            dv_t = np.asarray(tv, float)
            wob = np.asarray(tw, float)
            med = float(np.median(wob))
            wob = np.clip(wob / (med + 1e-9), 0.08, 6.0)
            seeds_t = _avg_seeds(rx_t, ry_t, du_t, dv_t, wob)
            params = [(22, 0), (30, 0), (40, 0),
                      (20, 1), (28, 1), (38, 1), (50, 1),
                      (26, 2), (36, 2), (48, 2)]
            fits = []
            for h, deg in params:
                best = None
                for seed in seeds_t:
                    res = _fit_track(rx_t, ry_t, du_t, dv_t, wob,
                                     float(h), deg, seed)
                    if res is not None and (best is None or res[0] < best[0]):
                        best = res
                if best is not None:
                    fits.append((best[0], best[1], best[2], h, deg))
            got = _combine_fits(fits)
            if got is not None:
                ut, vt = got
                if np.isfinite(ut) and np.isfinite(vt) and \
                        abs(ut) < 9.2 and abs(vt) < 9.2:
                    diff = float(np.hypot(ut - u_pool, vt - v_pool))
                    if diff <= 0.24:
                        wt = 0.78
                    elif diff <= 0.48:
                        wt = 0.55
                    elif diff <= 0.80:
                        wt = 0.22
                    else:
                        wt = 0.0
                    if wt > 0.0:
                        conf = float(np.clip((n_center - 8.0) / 18.0, 0.0, 1.0))
                        qconf = float(np.clip((qfrac - 0.38) / 0.38, 0.0, 1.0))
                        wt *= (0.58 + 0.26 * conf + 0.16 * qconf)
                        u = wt * ut + (1.0 - wt) * u_pool
                        v = wt * vt + (1.0 - wt) * v_pool

    # Signed multi-aperture central consensus. It is only allowed to move the
    # answer when several window sizes and independent preparations agree.
    cons = _central_consensus(A, B, G)
    if cons is not None:
        cu, cv, strong = cons
        d = float(np.hypot(cu - u, cv - v))
        if d <= 0.14:
            alpha = 0.34 if strong else 0.20
        elif d <= 0.38:
            alpha = 0.70 if strong else 0.30
        elif d <= 1.00:
            alpha = 0.88 if strong else 0.0
        else:
            alpha = 0.90 if strong else 0.0
        if alpha > 0.0:
            u = (1.0 - alpha) * u + alpha * cu
            v = (1.0 - alpha) * v + alpha * cv

    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 9.2 or abs(v) > 9.2:
        u, v = u_pool, v_pool
    return float(np.clip(u, -8.8, 8.8)), float(np.clip(v, -8.8, 8.8))
