import numpy as np
from scipy import ndimage as nd
from scipy.signal import fftconvolve

_CX = 63.5
_GRID = np.array([22.0, 32.0, 43.0, 53.0, 64.0, 74.0, 85.0, 95.0, 106.0])
_NG = 9
_W = 23
_HW = 11
_SEARCH = 9
_SCALE = 32.0
_SIGMA = 30.0

# Smooth flat-topped window: keeps sparse particles but suppresses edge leakage.
def _make_window(n=23, taper=4):
    h = np.ones(n, float)
    t = np.arange(1, taper + 1, dtype=float) / (taper + 1.0)
    ramp = 0.5 * (1.0 - np.cos(np.pi * t))
    h[:taper] = ramp
    h[-taper:] = ramp[::-1]
    return h

_h1 = _make_window()
_H = np.outer(_h1, _h1)
_HSUM = float(_H.sum())
_offs = np.arange(-_HW, _HW + 1, dtype=float)
_PATCH_VAR = float((_h1 * _offs * _offs).sum() / _h1.sum()) / (_SCALE * _SCALE)

# Least-squares fit of a local 2-D quadratic over a 3x3 correlation peak.
_yy3, _xx3 = np.mgrid[-1:2, -1:2]
_A3 = np.column_stack([
    _xx3.ravel() ** 2,
    _yy3.ravel() ** 2,
    (_xx3 * _yy3).ravel(),
    _xx3.ravel(),
    _yy3.ravel(),
    np.ones(9)
])
_QP = np.linalg.pinv(_A3)


def _prep(F, G):
    D = np.asarray(F, float) - np.asarray(G, float)
    return nd.gaussian_filter(D, 0.7) - nd.gaussian_filter(D, 2.2)


def _box_sums(A, w):
    S = np.zeros((A.shape[0] + 1, A.shape[1] + 1), float)
    S[1:, 1:] = A.cumsum(0).cumsum(1)
    return S[w:, w:] - S[:-w, w:] - S[w:, :-w] + S[:-w, :-w]


def _subpixel(C, py, px):
    n = C.shape[0]
    if 0 < py < n - 1 and 0 < px < n - 1:
        vals = C[py - 1:py + 2, px - 1:px + 2].ravel()
        a, b, c, d, e, _ = _QP @ vals
        det = 4.0 * a * b - c * c
        if a < -1e-8 and b < -1e-8 and det > 1e-10:
            sx = (-2.0 * b * d + c * e) / det
            sy = (c * d - 2.0 * a * e) / det
            if abs(sx) <= 0.8 and abs(sy) <= 0.8:
                return float(np.clip(sx, -0.8, 0.8)), float(np.clip(sy, -0.8, 0.8))
    c0 = C[py, px]
    sx = 0.0
    sy = 0.0
    if 0 < px < n - 1:
        l, r = C[py, px - 1], C[py, px + 1]
        den = l - 2.0 * c0 + r
        if den < -1e-12:
            sx = float(np.clip(0.5 * (l - r) / den, -0.7, 0.7))
    if 0 < py < n - 1:
        l, r = C[py - 1, px], C[py + 1, px]
        den = l - 2.0 * c0 + r
        if den < -1e-12:
            sy = float(np.clip(0.5 * (l - r) / den, -0.7, 0.7))
    return sx, sy


def _grid_corr(a, b):
    U = np.zeros((_NG, _NG), float)
    V = np.zeros((_NG, _NG), float)
    Ql = np.zeros((_NG, _NG), float)

    for iy, cyf in enumerate(_GRID):
        cy = int(cyf)
        for ix, cxf in enumerate(_GRID):
            cx = int(cxf)
            P0 = a[cy - _HW:cy + _HW + 1, cx - _HW:cx + _HW + 1]
            pm = float((P0 * _H).sum()) / _HSUM
            P = (P0 - pm) * _H
            pn = np.sqrt(float((P * P).sum())) + 1e-12

            Q = b[cy - _HW - _SEARCH:cy + _HW + _SEARCH + 1,
                  cx - _HW - _SEARCH:cx + _HW + _SEARCH + 1]
            corr = fftconvolve(Q, P[::-1, ::-1], mode='valid')

            S1 = _box_sums(Q, _W)
            S2 = _box_sums(Q * Q, _W)
            Eq = np.maximum(S2 - S1 * S1 / float(_W * _W), 1e-9)
            C = corr / (np.sqrt(Eq) * pn + 1e-12)

            py, px = np.unravel_index(np.argmax(C), C.shape)
            cmax = float(C[py, px])
            sx, sy = _subpixel(C, py, px)
            U[iy, ix] = (px - _SEARCH) + sx
            V[iy, ix] = (py - _SEARCH) + sy

            # Peak strength times uniqueness against distant secondary peaks.
            tmp = C.copy()
            y0 = max(0, py - 2)
            y1 = min(C.shape[0], py + 3)
            x0 = max(0, px - 2)
            x1 = min(C.shape[1], px + 3)
            tmp[y0:y1, x0:x1] = -1e9
            c2 = float(tmp.max())
            uni = float(np.clip((cmax - c2) / (max(cmax, 0.05) + 1e-9), 0.0, 1.0))
            cm = max(cmax, 0.02)
            Ql[iy, ix] = (cm * cm) * (0.2 + 0.8 * uni)
    return U, V, Ql


def _design_matrix():
    gx, gy = np.meshgrid(_GRID, _GRID)
    x = (gx.ravel() - _CX) / _SCALE
    y = (gy.ravel() - _CX) / _SCALE
    # Average of each basis term over the weighted correlation patch.
    M = np.column_stack([
        np.ones_like(x), x, y,
        x * x + _PATCH_VAR,
        x * y,
        y * y + _PATCH_VAR
    ])
    return M, gx.ravel(), gy.ravel()


_M_DESIGN, _GX_FLAT, _GY_FLAT = _design_matrix()
_R2 = (_GX_FLAT - _CX) ** 2 + (_GY_FLAT - _CX) ** 2
_SPATIAL_W = np.exp(-_R2 / (2.0 * _SIGMA * _SIGMA)) + 1e-6
_VAR_CENTRAL = 8.25 / (_SCALE * _SCALE)
_TARGET = np.array([1.0, 0.0, 0.0, _VAR_CENTRAL, 0.0, _VAR_CENTRAL])


def _robust_fit(M, u, v, wbase):
    npar = M.shape[1]
    eye = np.eye(npar)
    w = wbase.copy()
    cu = np.zeros(npar)
    cv = np.zeros(npar)

    for _ in range(7):
        H = M.T @ (M * w[:, None])
        tr = float(np.trace(H))
        H2 = H + eye * (1e-4 * tr / npar + 1e-12)
        rhs = np.column_stack([
            M.T @ (w * u),
            M.T @ (w * v)
        ])
        try:
            sol = np.linalg.solve(H2, rhs)
        except np.linalg.LinAlgError:
            sw = np.sqrt(np.maximum(w, 0.0))
            sol, *_ = np.linalg.lstsq(M * sw[:, None],
                                      np.column_stack([u * sw, v * sw]),
                                      rcond=None)
        cu = sol[:, 0]
        cv = sol[:, 1]
        ru = M @ cu - u
        rv = M @ cv - v
        rr = np.sqrt(ru * ru + rv * rv)
        med = float(np.median(rr))
        sc = max(0.25, 1.5 * med)
        w = wbase / (1.0 + (rr / sc) ** 2)
    return cu, cv


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)

    U, V, Ql = _grid_corr(a, b)
    u = U.ravel()
    v = V.ravel()

    wbase = _SPATIAL_W * (Ql.ravel() + 1e-5)
    cu, cv = _robust_fit(_M_DESIGN, u, v, wbase)

    u0 = float(_TARGET @ cu)
    v0 = float(_TARGET @ cv)

    if not (np.isfinite(u0) and np.isfinite(v0)) or abs(u0) > 15.0 or abs(v0) > 15.0:
        return float(U[_NG // 2, _NG // 2]), float(V[_NG // 2, _NG // 2])
    return u0, v0
