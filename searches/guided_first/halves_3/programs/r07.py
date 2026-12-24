import numpy as np
from scipy import ndimage as nd
from scipy.signal import fftconvolve

_CX = 63.5
_NG = 7
_GRID = np.array([28.0 + 12.0 * i for i in range(_NG)])
_GRI = _GRID.astype(int)
_W = 25
_HW = 12
_SEARCH = 8
_SCALE = 32.0

# Smooth flat-topped correlation window.
def _make_window(n=25, taper=5):
    h = np.ones(n, float)
    t = np.arange(1, taper + 1, dtype=float) / (taper + 1.0)
    ramp = 0.5 * (1.0 - np.cos(np.pi * t))
    h[:taper] = ramp
    h[-taper:] = ramp[::-1]
    return h

_h1 = _make_window()
_H = np.outer(_h1, _h1)
_HSUM = float(_H.sum())

# Quadratic fit of a 3x3 correlation peak.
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
        if a < -1e-9 and b < -1e-9 and det > 1e-10:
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
            pn = float(np.sqrt((P * P).sum())) + 1e-12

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
            U[iy, ix] = float(px - _SEARCH) + sx
            V[iy, ix] = float(py - _SEARCH) + sy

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

def _basis(x, y):
    X = (np.asarray(x, float) - _CX) / _SCALE
    Y = (np.asarray(y, float) - _CX) / _SCALE
    return np.column_stack([
        np.ones_like(X), X, Y,
        X * X, X * Y, Y * Y
    ])

_gx, _gy = np.meshgrid(_GRID, _GRID)
_GXF = _gx.ravel()
_GYF = _gy.ravel()
_MGRID = _basis(_GXF, _GYF)
_G_R2 = (_GXF - _CX) ** 2 + (_GYF - _CX) ** 2
_GRID_W = np.exp(-_G_R2 / (2.0 * 30.0 ** 2)) + 1e-6

def _robust_fit(M, u, v, wbase, iters=6):
    npar = M.shape[1]
    eye = np.eye(npar)
    w = np.maximum(np.asarray(wbase, float), 0.0).copy()
    cu = np.zeros(npar)
    cv = np.zeros(npar)

    for _ in range(iters):
        H = M.T @ (M * w[:, None])
        tr = float(np.trace(H))
        H2 = H + eye * (1e-4 * tr / npar + 1e-12)
        rhs = np.column_stack([M.T @ (w * u), M.T @ (w * v)])
        try:
            sol = np.linalg.solve(H2, rhs)
            cu, cv = sol[:, 0], sol[:, 1]
        except np.linalg.LinAlgError:
            sw = np.sqrt(np.maximum(w, 0.0))
            sol, *_ = np.linalg.lstsq(M * sw[:, None],
                                      np.column_stack([u * sw, v * sw]),
                                      rcond=None)
            cu, cv = sol[:, 0], sol[:, 1]

        ru = M @ cu - u
        rv = M @ cv - v
        rr = np.sqrt(ru * ru + rv * rv)
        med = float(np.median(rr))
        sc = max(0.20, 1.5 * med)
        w = np.maximum(wbase, 0.0) / (1.0 + (rr / sc) ** 2)
    return cu, cv

def _field(coef, x, y):
    X = (np.asarray(x, float) - _CX) / _SCALE
    Y = (np.asarray(y, float) - _CX) / _SCALE
    return (coef[0] + coef[1] * X + coef[2] * Y +
            coef[3] * X * X + coef[4] * X * Y + coef[5] * Y * Y)

def _bilinear_grid(M, x, y):
    g0 = _GRID[0]
    gs = 12.0
    fx = np.clip((np.asarray(x, float) - g0) / gs, 0.0, _NG - 1.000001)
    fy = np.clip((np.asarray(y, float) - g0) / gs, 0.0, _NG - 1.000001)
    ix = np.floor(fx).astype(int)
    iy = np.floor(fy).astype(int)
    tx = fx - ix
    ty = fy - iy
    return ((1.0 - ty) * ((1.0 - tx) * M[iy, ix] + tx * M[iy, ix + 1]) +
            ty * ((1.0 - tx) * M[iy + 1, ix] + tx * M[iy + 1, ix + 1]))

_YY, _XX = np.mgrid[:128, :128].astype(float)

def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)

    Ug, Vg, Qg = _grid_corr(a, b)
    Ug = np.nan_to_num(Ug)
    Vg = np.nan_to_num(Vg)
    Qg = np.clip(np.nan_to_num(Qg), 0.0, 4.0)

    wbase = _GRID_W * (Qg.ravel() + 0.01)
    cu0, cv0 = _robust_fit(_MGRID, Ug.ravel(), Vg.ravel(), wbase)
    fitU = (cu0[0] + cu0[1] * (_GXF - _CX) / _SCALE +
            cu0[2] * (_GYF - _CX) / _SCALE +
            cu0[3] * ((_GXF - _CX) / _SCALE) ** 2 +
            cu0[4] * ((_GXF - _CX) / _SCALE) * ((_GYF - _CX) / _SCALE) +
            cu0[5] * ((_GYF - _CX) / _SCALE) ** 2).reshape(_NG, _NG)
    fitV = (cv0[0] + cv0[1] * (_GXF - _CX) / _SCALE +
            cv0[2] * (_GYF - _CX) / _SCALE +
            cv0[3] * ((_GXF - _CX) / _SCALE) ** 2 +
            cv0[4] * ((_GXF - _CX) / _SCALE) * ((_GYF - _CX) / _SCALE) +
            cv0[5] * ((_GYF - _CX) / _SCALE) ** 2).reshape(_NG, _NG)

    dist = np.hypot(Ug - fitU, Vg - fitV)
    bad = ((Qg < 0.003) | (dist > 6.0) |
           (~np.isfinite(Ug)) | (~np.isfinite(Vg)) |
           (np.abs(Ug) > 12.0) | (np.abs(Vg) > 12.0))
    Uc = np.where(bad, fitU, Ug)
    Vc = np.where(bad, fitV, Vg)

    # Dense bilinear seed field.
    U = _bilinear_grid(Uc, _XX, _YY)
    V = _bilinear_grid(Vc, _XX, _YY)

    # Precompute warped-gradient image and spline of B.
    b_sp = nd.spline_filter(b, order=3, mode='nearest')
    bx = nd.gaussian_filter(b, 0.65, order=(0, 1), mode='nearest')
    by = nd.gaussian_filter(b, 0.65, order=(1, 0), mode='nearest')

    # Coarse-to-fine dense warped Lucas-Kanade.
    schedule = ((8.0, 2, 2.2), (5.5, 3, 1.6), (4.0, 2, 1.2))

    for sig, nit, sm in schedule:
        for _ in range(nit):
            yy = _YY + V
            xx = _XX + U
            valid = ((yy >= 1.5) & (yy <= 125.5) &
                     (xx >= 1.5) & (xx <= 125.5))
            vv = valid.astype(float)

            bw = nd.map_coordinates(b_sp, [yy, xx], order=3,
                                    prefilter=False, mode='nearest')
            gx = nd.map_coordinates(bx, [yy, xx], order=1,
                                    prefilter=False, mode='nearest')
            gy = nd.map_coordinates(by, [yy, xx], order=1,
                                    prefilter=False, mode='nearest')

            r = bw - a
            g2 = (gx * gx + gy * gy) * vv
            den = float(g2.sum()) + 1e-9
            sc = float(np.sqrt(float((g2 * r * r).sum()) / den)) + 1e-9
            w = vv / (1.0 + (r / (2.5 * sc)) ** 2)

            A11 = nd.gaussian_filter(w * gx * gx, sig, mode='nearest')
            A12 = nd.gaussian_filter(w * gx * gy, sig, mode='nearest')
            A22 = nd.gaussian_filter(w * gy * gy, sig, mode='nearest')
            B1 = -nd.gaussian_filter(w * gx * r, sig, mode='nearest')
            B2 = -nd.gaussian_filter(w * gy * r, sig, mode='nearest')

            E = A11 + A22
            reg = 0.03 * E + 1e-8
            aa = A11 + reg
            bb = A22 + reg
            det = aa * bb - A12 * A12
            good = det > 1e-12
            du = np.zeros_like(A11)
            dv = np.zeros_like(A11)
            du[good] = (bb[good] * B1[good] - A12[good] * B2[good]) / det[good]
            dv[good] = (aa[good] * B2[good] - A12[good] * B1[good]) / det[good]
            du = np.clip(np.nan_to_num(du), -1.5, 1.5)
            dv = np.clip(np.nan_to_num(dv), -1.5, 1.5)

            # Reliability-weighted spatial smoothing of the correction.
            if np.any(vv > 0.5):
                baseE = float(np.median(E[vv > 0.5])) + 1e-9
            else:
                baseE = 1e-9
            rel = vv * E / (E + 0.15 * baseE + 1e-9)
            den_s = nd.gaussian_filter(rel, sm, mode='nearest') + 1e-4
            du_s = nd.gaussian_filter(du * rel, sm, mode='nearest') / den_s
            dv_s = nd.gaussian_filter(dv * rel, sm, mode='nearest') / den_s

            upd_u = np.clip(np.nan_to_num(du_s), -0.8, 0.8)
            upd_v = np.clip(np.nan_to_num(dv_s), -0.8, 0.8)
            U = U + upd_u
            V = V + upd_v

    u = float(U[59:69, 59:69].mean())
    v = float(V[59:69, 59:69].mean())

    if not (np.isfinite(u) and np.isfinite(v)) or abs(u) > 15.0 or abs(v) > 15.0:
        cu = _robust_fit(_MGRID, Uc.ravel(), Vc.ravel(), Qg.ravel() * _GRID_W + 1e-6)
        u = float(_field(cu[0] if cu.ndim == 2 else cu, _XX, _YY).mean()) if False else float(U[63, 63])
        v = float(V[63, 63])
    return u, v
