import numpy as np
from scipy import ndimage as nd
from scipy.signal import fftconvolve

_CX = 63.5
_SCALE = 32.0
_GRID = np.array([22.0, 43.0, 64.0, 85.0, 106.0], float)


def _parab(l, c, r):
    d = l - 2.0 * c + r
    if d < -1e-12:
        return float(np.clip(0.5 * (l - r) / d, -0.65, 0.65))
    return 0.0


def _prep(F, G):
    D = np.asarray(F, float) - np.asarray(G, float)
    return nd.gaussian_filter(D, 0.75) - nd.gaussian_filter(D, 2.8)


def _box_sums(A, w):
    S = np.zeros((A.shape[0] + 1, A.shape[1] + 1), float)
    S[1:, 1:] = A.cumsum(0).cumsum(1)
    return S[w:, w:] - S[:-w, w:] - S[w:, :-w] + S[:-w, :-w]


def _grid_corr(a, b):
    w, h, s = 25, 12, 9
    hh = np.hanning(w)
    H = np.outer(hh, hh)
    hs = float(H.sum()) + 1e-12
    U = np.zeros((5, 5), float)
    V = np.zeros((5, 5), float)
    Ql = np.zeros((5, 5), float)

    for iy, cyf in enumerate(_GRID):
        cy = int(cyf)
        for ix, cxf in enumerate(_GRID):
            cx = int(cxf)
            P = a[cy - h:cy + h + 1, cx - h:cx + h + 1].copy()
            P = (P - (P * H).sum() / hs) * H
            pn = np.sqrt((P * P).sum()) + 1e-9

            Q = b[cy - h - s:cy + h + s + 1, cx - h - s:cx + h + s + 1]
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
            Ql[iy, ix] = 0.1 + float(np.clip(C[py, px], 0.0, 1.0)) ** 2
    return U, V, Ql


def _basis(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)


def _seed_fit(U, V, qual):
    gx, gy = np.meshgrid(_GRID, _GRID)
    xv = (gx.ravel() - _CX) / _SCALE
    yv = (gy.ravel() - _CX) / _SCALE
    B = _basis(xv, yv)
    u = U.ravel()
    v = V.ravel()

    r2 = (gx.ravel() - _CX) ** 2 + (gy.ravel() - _CX) ** 2
    wbase = np.exp(-r2 / (2.0 * 30.0 * 30.0)) * qual.ravel()
    w = wbase.copy()
    sol = np.zeros((6, 2), float)

    for _ in range(5):
        H = B.T @ (B * w[:, None])
        rhs = np.column_stack([B.T @ (w * u), B.T @ (w * v)])
        tr = float(np.trace(H)) + 1e-12
        H += np.eye(6) * (1e-4 * tr / 6.0 + 1e-12)
        try:
            sol = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            sol, *_ = np.linalg.lstsq(B * np.sqrt(w)[:, None],
                                      np.column_stack([u * np.sqrt(w), v * np.sqrt(w)]),
                                      rcond=None)
        ru = B @ sol[:, 0] - u
        rv = B @ sol[:, 1] - v
        rr = np.sqrt(ru * ru + rv * rv)
        med = float(np.median(rr))
        scl = max(0.25, 1.5 * med)
        w = wbase / (1.0 + (rr / scl) ** 2)

    return np.concatenate([sol[:, 0], sol[:, 1]])


def _center_avg(p):
    corr = 8.25 / (_SCALE * _SCALE)
    u = p[0] + corr * (p[3] + p[5])
    v = p[6] + corr * (p[9] + p[11])
    return float(u), float(v)


def _refine(a, b, p, seed_uv):
    n, m = a.shape
    Y, X = np.mgrid[:n, :m].astype(float)
    x = (X - _CX) / _SCALE
    y = (Y - _CX) / _SCALE
    Bs = _basis(x, y)
    Bf = Bs.reshape(-1, 6)
    r2 = (X - _CX) ** 2 + (Y - _CX) ** 2

    p = np.asarray(p, float).copy()
    eye12 = np.eye(12)

    for sg, sw, its in ((1.1, 28.0, 5), (0.55, 22.0, 4), (0.0, 18.0, 5)):
        if sg > 0:
            a_s = nd.gaussian_filter(a, sg)
            b_s = nd.gaussian_filter(b, sg)
        else:
            a_s = a
            b_s = b

        gyb, gxb = np.gradient(b_s)
        w0 = np.exp(-r2 / (2.0 * sw * sw))

        for _ in range(its):
            Uf = Bs @ p[:6]
            Vf = Bs @ p[6:]
            xx = X + Uf
            yy = Y + Vf

            bw = nd.map_coordinates(b_s, [yy, xx], order=3, mode='nearest')
            bx = nd.map_coordinates(gxb, [yy, xx], order=1, mode='nearest')
            by = nd.map_coordinates(gyb, [yy, xx], order=1, mode='nearest')

            r = bw - a_s
            valid = (xx >= 0.0) & (xx <= m - 1.0) & (yy >= 0.0) & (yy <= n - 1.0)
            wv = w0 * valid
            den = float(wv.sum()) + 1e-12
            sc = np.sqrt(float((wv * r * r).sum()) / den) + 1e-9
            w = wv / (1.0 + (r / (2.0 * sc)) ** 2)

            J = np.empty((n * m, 12), float)
            J[:, :6] = Bf * bx.ravel()[:, None]
            J[:, 6:] = Bf * by.ravel()[:, None]

            wf = w.ravel()
            rf = r.ravel()
            H = J.T @ (J * wf[:, None])
            rhs = J.T @ (wf * rf)
            tr = float(np.trace(H))
            if not np.isfinite(tr) or tr <= 0.0:
                break
            H += eye12 * (1e-4 * tr / 12.0 + 1e-12)

            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp, *_ = np.linalg.lstsq(H, -rhs, rcond=None)

            if not np.all(np.isfinite(dp)):
                break

            dp[0] = np.clip(dp[0], -0.8, 0.8)
            dp[6] = np.clip(dp[6], -0.8, 0.8)
            for k in (1, 2, 7, 8):
                dp[k] = np.clip(dp[k], -1.2, 1.2)
            for k in (3, 4, 5, 9, 10, 11):
                dp[k] = np.clip(dp[k], -0.6, 0.6)

            p += dp
            small_shift = abs(dp[0]) + abs(dp[6]) < 4e-3
            small_shape = np.max(np.abs(dp[[1, 2, 3, 4, 5, 7, 8, 9, 10, 11]])) < 3e-2
            if small_shift and small_shape:
                break

    u, v = _center_avg(p)
    if not (np.isfinite(u) and np.isfinite(v)) or abs(u) > 20.0 or abs(v) > 20.0:
        return seed_uv
    return u, v


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)

    Ug, Vg, Qg = _grid_corr(a, b)
    p0 = _seed_fit(Ug, Vg, Qg)
    seed_uv = _center_avg(p0)

    return _refine(a, b, p0, seed_uv)
