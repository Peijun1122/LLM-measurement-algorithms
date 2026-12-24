import numpy as np
from scipy import ndimage as nd
from scipy.signal import fftconvolve

_CX = 63.5
_GX = np.array([23.0, 44.0, 64.0, 85.0, 105.0])


def _parab(l, c, r):
    d = l - 2.0 * c + r
    if d < -1e-12:
        return float(np.clip(0.5 * (l - r) / d, -0.6, 0.6))
    return 0.0


def _prep(F, G):
    D = np.asarray(F, float) - np.asarray(G, float)
    a = nd.gaussian_filter(D, 0.7) - nd.gaussian_filter(D, 2.8)
    return a


def _box_sums(A, w):
    S = np.zeros((A.shape[0] + 1, A.shape[1] + 1), float)
    S[1:, 1:] = A.cumsum(0).cumsum(1)
    return S[w:, w:] - S[:-w, w:] - S[w:, :-w] + S[:-w, :-w]


def _grid_corr(a, b):
    w, h, s = 28, 14, 9
    h1 = np.hanning(w)
    H = np.outer(h1, h1)
    hsum = float(H.sum()) + 1e-12
    U = np.zeros((5, 5), float)
    V = np.zeros((5, 5), float)
    for iy in range(5):
        cy = int(_GX[iy] + 0.5)
        for ix in range(5):
            cx = int(_GX[ix] + 0.5)
            P = a[cy - h:cy + h, cx - h:cx + h].copy()
            P = (P - (P * H).sum() / hsum) * H
            pn = np.sqrt((P * P).sum()) + 1e-9
            Q = b[cy - h - s:cy + h + s, cx - h - s:cx + h + s]
            corr = fftconvolve(Q, P[::-1, ::-1], mode='valid')
            S1 = _box_sums(Q, w)
            S2 = _box_sums(Q * Q, w)
            Eq = np.maximum(S2 - S1 * S1 / (w * w), 1e-9)
            C = corr / (np.sqrt(Eq) * pn + 1e-9)
            py, px = np.unravel_index(np.argmax(C), C.shape)
            sx = _parab(C[py, px - 1], C[py, px], C[py, px + 1]) if 0 < px < C.shape[1] - 1 else 0.0
            sy = _parab(C[py - 1, px], C[py, px], C[py + 1, px]) if 0 < py < C.shape[0] - 1 else 0.0
            U[iy, ix] = (px - s) + sx
            V[iy, ix] = (py - s) + sy
    return U, V


def _bilinear(M, x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ix = np.clip(np.searchsorted(_GX, x) - 1, 0, 3)
    iy = np.clip(np.searchsorted(_GX, y) - 1, 0, 3)
    tx = np.clip((x - _GX[ix]) / (_GX[ix + 1] - _GX[ix]), 0.0, 1.0)
    ty = np.clip((y - _GX[iy]) / (_GX[iy + 1] - _GX[iy]), 0.0, 1.0)
    m00 = M[iy, ix]
    m01 = M[iy, ix + 1]
    m10 = M[iy + 1, ix]
    m11 = M[iy + 1, ix + 1]
    return ((1.0 - ty) * ((1.0 - tx) * m00 + tx * m01) +
            ty * ((1.0 - tx) * m10 + tx * m11))


def _detect(s, max_n=700, margin=8):
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med)))
    sig = 1.4826 * mad + 1e-9
    thr = med + 1.25 * sig
    mx = nd.maximum_filter(s, size=3, mode='nearest')
    m = (s == mx) & (s > thr)
    m[:margin, :] = False
    m[-margin:, :] = False
    m[:, :margin] = False
    m[:, -margin:] = False
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return np.zeros((0, 2), float)
    vals = s[ys, xs]
    if len(vals) > max_n:
        keep = np.argpartition(vals, -max_n)[-max_n:]
        ys, xs, vals = ys[keep], xs[keep], s[ys[keep], xs[keep]]
    lx = s[ys, xs - 1]
    rx = s[ys, xs + 1]
    ly = s[ys - 1, xs]
    ry = s[ys + 1, xs]
    dx = lx - 2.0 * vals + rx
    dy = ly - 2.0 * vals + ry
    sx = np.where(dx < -1e-12, 0.5 * (lx - rx) / np.where(dx < -1e-12, dx, -1.0), 0.0)
    sy = np.where(dy < -1e-12, 0.5 * (ly - ry) / np.where(dy < -1e-12, dy, -1.0), 0.0)
    sx = np.clip(sx, -0.6, 0.6)
    sy = np.clip(sy, -0.6, 0.6)
    return np.column_stack([xs + sx, ys + sy])


def _match(a_xy, b_xy, ux, uy, rad):
    if len(a_xy) == 0 or len(b_xy) == 0:
        return np.array([], int), np.array([], int)
    px = a_xy[:, 0] + ux
    py = a_xy[:, 1] + uy
    dx = px[:, None] - b_xy[None, :, 0]
    dy = py[:, None] - b_xy[None, :, 1]
    d2 = dx * dx + dy * dy
    jbest = np.argmin(d2, axis=1)
    dmin = np.sqrt(d2[np.arange(len(px)), jbest])
    order = np.argsort(dmin)
    used = np.zeros(len(b_xy), bool)
    ii = []
    jj = []
    for k in order:
        if dmin[k] >= rad:
            break
        j = int(jbest[k])
        if not used[j]:
            used[j] = True
            ii.append(int(k))
            jj.append(j)
    return np.asarray(ii, int), np.asarray(jj, int)


def _basis(x, y, deg):
    X = (np.asarray(x, float) - _CX) / 20.0
    Y = (np.asarray(y, float) - _CX) / 20.0
    one = np.ones_like(X)
    if deg == 2:
        return np.column_stack([one, X, Y, X * X, X * Y, Y * Y])
    if deg == 1:
        return np.column_stack([one, X, Y])
    return one[:, None]


def _fit(x, y, u, v, deg, sigma=18.0):
    B = _basis(x, y, deg)
    n, p = B.shape
    r2 = (x - _CX) ** 2 + (y - _CX) ** 2
    w0 = np.exp(-r2 / (2.0 * sigma * sigma)) + 1e-6
    w = w0.copy()
    diag = np.ones(p, float)
    diag[0] = 0.01
    if deg == 2:
        diag[3:] = 3.0
    pu = np.zeros(p)
    pv = np.zeros(p)
    for _ in range(4):
        H = B.T @ (B * w[:, None])
        rhs_u = B.T @ (w * u)
        rhs_v = B.T @ (w * v)
        scale = max(float(np.trace(H)), 1e-9)
        H2 = H + np.diag(1e-5 * scale * diag)
        try:
            sol = np.linalg.solve(H2, np.column_stack([rhs_u, rhs_v]))
            pu, pv = sol[:, 0], sol[:, 1]
        except np.linalg.LinAlgError:
            sol, *_ = np.linalg.lstsq(B * np.sqrt(w)[:, None], np.column_stack([u * np.sqrt(w), v * np.sqrt(w)]), rcond=None)
            pu, pv = sol[:, 0], sol[:, 1]
        rr = np.sqrt((B @ pu - u) ** 2 + (B @ pv - v) ** 2)
        med = float(np.median(rr))
        scl = max(0.35, 1.5 * med)
        w = w0 / (1.0 + (rr / scl) ** 2)
    return pu, pv


def _auto_fit(xy, disp):
    n = len(xy)
    if n == 0:
        return None, 0
    if n >= 18:
        deg = 2
    elif n >= 5:
        deg = 1
    else:
        deg = 0
    pu, pv = _fit(xy[:, 0], xy[:, 1], disp[:, 0], disp[:, 1], deg)
    return (pu, pv), deg


def _eval(p, deg, x, y):
    B = _basis(x, y, deg)
    return B @ p[0], B @ p[1]


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    a = _prep(A, G)
    b = _prep(B, G)

    Ug, Vg = _grid_corr(a, b)
    fallback_u = float(_bilinear(Ug, _CX, _CX))
    fallback_v = float(_bilinear(Vg, _CX, _CX))

    pa = _detect(a)
    pb = _detect(b)
    if len(pa) < 2 or len(pb) < 2:
        return fallback_u, fallback_v

    ra = (pa[:, 0] - _CX) ** 2 + (pa[:, 1] - _CX) ** 2
    rb = (pb[:, 0] - _CX) ** 2 + (pb[:, 1] - _CX) ** 2
    ca = pa[ra <= 32.0 ** 2]
    cb = pb[rb <= 45.0 ** 2]
    if len(ca) == 0 or len(cb) == 0:
        return fallback_u, fallback_v

    ug = _bilinear(Ug, ca[:, 0], ca[:, 1])
    vg = _bilinear(Vg, ca[:, 0], ca[:, 1])
    ii, jj = _match(ca, cb, ug, vg, 3.2)
    if len(ii) < 4:
        ii, jj = _match(ca, cb, ug, vg, 4.5)
    if len(ii) == 0:
        return fallback_u, fallback_v

    xy0 = ca[ii]
    disp0 = cb[jj] - xy0
    p0, deg0 = _auto_fit(xy0, disp0)
    if p0 is None:
        return fallback_u, fallback_v

    u1, v1 = _eval(p0, deg0, ca[:, 0], ca[:, 1])
    ii2, jj2 = _match(ca, cb, u1, v1, 2.1)
    pbest, dbest = p0, deg0
    if len(ii2) >= max(3, int(0.55 * len(ii))):
        xy2 = ca[ii2]
        disp2 = cb[jj2] - xy2
        p2, deg2 = _auto_fit(xy2, disp2)
        if p2 is not None:
            pbest, dbest = p2, deg2

    pu, pv = pbest
    u0 = float(pu[0])
    v0 = float(pv[0])
    if dbest == 2:
        corr = (8.25 / 400.0)
        u0 += corr * float(pu[3] + pu[5])
        v0 += corr * float(pv[3] + pv[5])
    return u0, v0
