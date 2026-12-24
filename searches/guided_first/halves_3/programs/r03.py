import numpy as np
from scipy import ndimage as nd
from scipy.signal import fftconvolve

_NIMG = 128
_CX = 63.5
_GX = np.array([22.0, 43.0, 64.0, 85.0, 106.0], float)

# bilinear knot grid covering the useful central context
_K0 = 34.0
_KS = 12.0
_NK = 6
_NC = _NK * _NK


def _phi_matrix(x, y):
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    n = x.size
    gx = (x - _K0) / _KS
    gy = (y - _K0) / _KS
    ix = np.clip(np.floor(gx), 0, _NK - 2).astype(int)
    iy = np.clip(np.floor(gy), 0, _NK - 2).astype(int)
    tx = gx - ix
    ty = gy - iy
    P = np.zeros((n, _NC), float)
    rows = np.arange(n)
    for dy, wy in ((0, 1.0 - ty), (1, ty)):
        for dx, wx in ((0, 1.0 - tx), (1, tx)):
            col = (iy + dy) * _NK + (ix + dx)
            P[rows, col] += wx * wy
    return P


# fixed fit pixels: the central 61 x 61 square
_yy, _xx = np.mgrid[34:95, 34:95]
_XF = _xx.ravel().astype(float)
_YF = _yy.ravel().astype(float)
_XM = _xx.ravel().astype(int)
_YM = _yy.ravel().astype(int)
_PHI = _phi_matrix(_XF, _YF)
_R2 = (_XF - _CX) ** 2 + (_YF - _CX) ** 2
_W0 = np.exp(-_R2 / (2.0 * 24.0 ** 2)) + 1e-8

# exact average basis over the central 10 x 10 pixels (indices 59..68)
_cx, _cy = np.meshgrid(np.arange(59.0, 69.0), np.arange(59.0, 69.0))
_QS = _phi_matrix(_cx.ravel(), _cy.ravel()).mean(axis=0)

# second-difference smoothness operator on knot coefficients
_rows = []
for i in range(_NK):
    for j in range(1, _NK - 1):
        r = np.zeros(_NC)
        r[i * _NK + j - 1] = 1.0
        r[i * _NK + j] = -2.0
        r[i * _NK + j + 1] = 1.0
        _rows.append(r)
for i in range(1, _NK - 1):
    for j in range(_NK):
        r = np.zeros(_NC)
        r[(i - 1) * _NK + j] = 1.0
        r[i * _NK + j] = -2.0
        r[(i + 1) * _NK + j] = 1.0
        _rows.append(r)
_D2 = np.asarray(_rows)
_LAP = _D2.T @ _D2


def _prep(F, G):
    D = np.asarray(F, float) - np.asarray(G, float)
    return nd.gaussian_filter(D, 0.75) - nd.gaussian_filter(D, 2.8)


def _box_sums(A, w):
    S = np.zeros((A.shape[0] + 1, A.shape[1] + 1), float)
    S[1:, 1:] = A.cumsum(0).cumsum(1)
    return S[w:, w:] - S[:-w, w:] - S[w:, :-w] + S[:-w, :-w]


def _parab(l, c, r):
    d = l - 2.0 * c + r
    if d < -1e-12:
        return float(np.clip(0.5 * (l - r) / d, -0.65, 0.65))
    return 0.0


def _grid_corr(a, b):
    w, h, s = 25, 12, 9
    hh = np.hanning(w)
    H = np.outer(hh, hh)
    hs = float(H.sum()) + 1e-12
    U = np.zeros((5, 5), float)
    V = np.zeros((5, 5), float)
    Ql = np.zeros((5, 5), float)

    for iy, cyf in enumerate(_GX):
        cy = int(cyf)
        for ix, cxf in enumerate(_GX):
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


def _bilinear(M, x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ix = np.clip(np.searchsorted(_GX, x) - 1, 0, 3)
    iy = np.clip(np.searchsorted(_GX, y) - 1, 0, 3)
    tx = np.clip((x - _GX[ix]) / (_GX[ix + 1] - _GX[ix]), 0.0, 1.0)
    ty = np.clip((y - _GX[iy]) / (_GX[iy + 1] - _GX[iy]), 0.0, 1.0)
    return ((1.0 - ty) * ((1.0 - tx) * M[iy, ix] + tx * M[iy, ix + 1]) +
            ty * ((1.0 - tx) * M[iy + 1, ix] + tx * M[iy + 1, ix + 1]))


def _qbasis(x, y):
    X = (np.asarray(x, float) - _CX) / 32.0
    Y = (np.asarray(y, float) - _CX) / 32.0
    return np.stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y], axis=-1)


def _quad_seed(U, V, Q):
    gx, gy = np.meshgrid(_GX, _GX)
    x = gx.ravel()
    y = gy.ravel()
    B = _qbasis(x, y)
    u = U.ravel()
    v = V.ravel()
    r2 = (x - _CX) ** 2 + (y - _CX) ** 2
    wb = np.exp(-r2 / (2.0 * 30.0 ** 2)) * Q.ravel()
    w = wb.copy()
    sol = np.zeros((6, 2), float)
    for _ in range(4):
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
        sc = max(0.25, 1.5 * med)
        w = wb / (1.0 + (rr / sc) ** 2)
    return sol


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)

    Ug, Vg, Qg = _grid_corr(a, b)

    # quadratic fallback protects knot seeding against a false local peak
    qs = _quad_seed(Ug, Vg, Qg)
    kx, ky = np.meshgrid(np.linspace(_K0, _K0 + _KS * (_NK - 1), _NK),
                         np.linspace(_K0, _K0 + _KS * (_NK - 1), _NK))
    lu = _bilinear(Ug, kx, ky)
    lv = _bilinear(Vg, kx, ky)
    lq = _bilinear(Qg, kx, ky)
    Bq = _qbasis(kx, ky)
    qu = Bq @ qs[:, 0]
    qv = Bq @ qs[:, 1]
    bad = ((lu - qu) ** 2 + (lv - qv) ** 2) > 3.0 ** 2
    lu = np.where(bad, qu, lu)
    lv = np.where(bad, qv, lv)

    cu = lu.ravel().copy()
    cv = lv.ravel().copy()
    seed_u = float(_QS @ cu)
    seed_v = float(_QS @ cv)

    eye = np.eye(_NC)

    for sg, its in ((1.0, 4), (0.0, 5)):
        if sg > 0.0:
            a_s = nd.gaussian_filter(a, sg)
            b_s = nd.gaussian_filter(b, sg)
        else:
            a_s = a
            b_s = b

        am = a_s[_YM, _XM]
        gyb, gxb = np.gradient(b_s)
        b_spline = nd.spline_filter(b_s, order=3, mode='nearest')

        for _ in range(its):
            U = _PHI @ cu
            V = _PHI @ cv
            xx = _XF + U
            yy = _YF + V

            bw = nd.map_coordinates(b_spline, [yy, xx], order=3,
                                    prefilter=False, mode='nearest')
            bx = nd.map_coordinates(gxb, [yy, xx], order=1,
                                    prefilter=False, mode='nearest')
            by = nd.map_coordinates(gyb, [yy, xx], order=1,
                                    prefilter=False, mode='nearest')

            r = bw - am
            g2 = bx * bx + by * by
            den_g = float((_W0 * g2).sum()) + 1e-12
            sc = np.sqrt(float((_W0 * g2 * r * r).sum()) / den_g) + 1e-9
            w = _W0 / (1.0 + (r / (2.5 * sc)) ** 2)

            ax = _PHI * bx[:, None]
            ay = _PHI * by[:, None]
            awx = ax * w[:, None]
            awy = ay * w[:, None]
            Huu = ax.T @ awx
            Huv = ax.T @ awy
            Hvv = ay.T @ awy
            wr = w * r
            rhs_u = ax.T @ wr
            rhs_v = ay.T @ wr

            avgd = (float(np.trace(Huu)) + float(np.trace(Hvv))) / (2.0 * _NC) + 1e-12
            reg = 0.04 * avgd * _LAP + (1e-4 * avgd + 1e-12) * eye
            Huu = Huu + reg
            Hvv = Hvv + reg

            H = np.empty((2 * _NC, 2 * _NC), float)
            H[:_NC, :_NC] = Huu
            H[:_NC, _NC:] = Huv
            H[_NC:, :_NC] = Huv.T
            H[_NC:, _NC:] = Hvv
            rhs = np.concatenate([rhs_u, rhs_v])

            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp, *_ = np.linalg.lstsq(H, -rhs, rcond=None)
            if not np.all(np.isfinite(dp)):
                break

            dp[:_NC] = np.clip(dp[:_NC], -0.9, 0.9)
            dp[_NC:] = np.clip(dp[_NC:], -0.9, 0.9)
            cu += dp[:_NC]
            cv += dp[_NC:]

            if np.max(np.abs(dp)) < 3e-3:
                break

    u = float(_QS @ cu)
    v = float(_QS @ cv)
    if not (np.isfinite(u) and np.isfinite(v)) or abs(u) > 15.0 or abs(v) > 15.0:
        return seed_u, seed_v
    return u, v
