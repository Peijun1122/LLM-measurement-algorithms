import numpy as np
from scipy import ndimage as nd
from scipy.signal import fftconvolve

_CX = 63.5
_SCALE = 30.0
_NG = 7
_GRID = np.array([28.0 + 12.0 * i for i in range(_NG)])
_GRI = _GRID.astype(int)

# Correlation windows: wide first pass, smaller residual pass.
_W1, _HALF1, _S1, _TAPER1 = 27, 13, 8, 5
_W2, _HALF2, _S2, _TAPER2 = 19, 9, 6, 4


def _make_window(n, taper):
    h = np.ones(n, float)
    t = np.arange(1, taper + 1, dtype=float) / (taper + 1.0)
    ramp = 0.5 * (1.0 - np.cos(np.pi * t))
    h[:taper] = ramp
    h[-taper:] = ramp[::-1]
    return h


def _prep_window(n, taper):
    h1 = _make_window(n, taper)
    W = np.outer(h1, h1)
    offs = np.arange(n, dtype=float) - (n // 2)
    var = float((h1 * offs * offs).sum() / h1.sum())
    return W, float(W.sum()), var


_WIN1, _WSUM1, _VAR1 = _prep_window(_W1, _TAPER1)
_WIN2, _WSUM2, _VAR2 = _prep_window(_W2, _TAPER2)
_PV1 = _VAR1 / (_SCALE * _SCALE)
_VC = 8.25 / (_SCALE * _SCALE)

# Least-squares quadratic fit to a 3x3 correlation peak.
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

# Warp coordinates.
_YY, _XX = np.mgrid[:128, :128].astype(float)
_YI = (_YY - _GRID[0]) / 12.0
_XI = (_XX - _GRID[0]) / 12.0

# Final local-quadratic design over grid nodes.
_gx, _gy = np.meshgrid(_GRID, _GRID)
_GXF = _gx.ravel()
_GYF = _gy.ravel()


def _basis(x, y, pv=0.0):
    X = (np.asarray(x, float) - _CX) / _SCALE
    Y = (np.asarray(y, float) - _CX) / _SCALE
    return np.column_stack([
        np.ones_like(X), X, Y,
        X * X + pv, X * Y, Y * Y + pv
    ])


_MFINAL = _basis(_GXF, _GYF, 0.0)
_R2 = (_GXF - _CX) ** 2 + (_GYF - _CX) ** 2
_SPATIAL = np.exp(-_R2 / (2.0 * 24.0 * 24.0)) + 1e-8


def _prep(F, G):
    D = np.asarray(F, float) - np.asarray(G, float)
    return nd.gaussian_filter(D, 0.7) - nd.gaussian_filter(D, 2.4)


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
        if a < -1e-9 and b < -1e-9 and det > 1e-11:
            sx = (-2.0 * b * d + c * e) / det
            sy = (c * d - 2.0 * a * e) / det
            if abs(sx) <= 0.85 and abs(sy) <= 0.85:
                return float(np.clip(sx, -0.85, 0.85)), float(np.clip(sy, -0.85, 0.85))

    sx = 0.0
    sy = 0.0
    c0 = C[py, px]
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


def _corr_at(a, b, cy, cx, w, half, search, W, Wsum):
    P0 = a[cy - half:cy + half + 1, cx - half:cx + half + 1]
    pm = float((P0 * W).sum()) / Wsum
    P = (P0 - pm) * W
    pn = float(np.sqrt((P * P).sum())) + 1e-12

    size = w + 2 * search
    y0 = cy - half - search
    x0 = cx - half - search
    Q = b[y0:y0 + size, x0:x0 + size]

    corr = fftconvolve(Q, P[::-1, ::-1], mode='valid')
    S1 = _box_sums(Q, w)
    S2 = _box_sums(Q * Q, w)
    Eq = np.maximum(S2 - S1 * S1 / float(w * w), 1e-9)
    C = corr / (np.sqrt(Eq) * pn + 1e-12)

    py, px = np.unravel_index(np.argmax(C), C.shape)
    cmax = float(C[py, px])
    sx, sy = _subpixel(C, py, px)

    u = float(px - search) + sx
    v = float(py - search) + sy

    tmp = C.copy()
    y_a = max(0, py - 2)
    y_b = min(C.shape[0], py + 3)
    x_a = max(0, px - 2)
    x_b = min(C.shape[1], px + 3)
    tmp[y_a:y_b, x_a:x_b] = -1e9
    c2 = float(tmp.max()) if tmp.size else -1.0
    uni = float(np.clip((cmax - c2) / (max(cmax, 0.05) + 1e-9), 0.0, 1.0))

    if cmax > 0.0:
        q = (cmax * cmax) * (0.2 + 0.8 * uni)
    else:
        q = 0.0

    bound = (py == 0 or py == C.shape[0] - 1 or px == 0 or px == C.shape[1] - 1)
    if bound:
        q *= 0.05
    return u, v, q


def _corr_grid(a, b, w, half, search, W, Wsum):
    U = np.zeros((_NG, _NG), float)
    V = np.zeros((_NG, _NG), float)
    Ql = np.zeros((_NG, _NG), float)
    for iy in range(_NG):
        cy = int(_GRI[iy])
        for ix in range(_NG):
            cx = int(_GRI[ix])
            u, v, q = _corr_at(a, b, cy, cx, w, half, search, W, Wsum)
            U[iy, ix] = u
            V[iy, ix] = v
            Ql[iy, ix] = q
    return U, V, Ql


def _fit_poly(M, u, v, wbase, iters=6):
    npar = M.shape[1]
    eye = np.eye(npar)
    w = np.maximum(np.asarray(wbase, float), 0.0)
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
            sol, *_ = np.linalg.lstsq(
                M * sw[:, None],
                np.column_stack([u * sw, v * sw]),
                rcond=None
            )
            cu, cv = sol[:, 0], sol[:, 1]

        ru = M @ cu - u
        rv = M @ cv - v
        rr = np.sqrt(ru * ru + rv * rv)
        med = float(np.median(rr))
        scl = max(0.15, 1.5 * med)
        w = np.maximum(wbase, 0.0) / (1.0 + (rr / scl) ** 2)

    return cu, cv


def _center_bilinear(M, x, y):
    gx = _GRID
    gy = _GRID
    ix = int(np.clip(np.searchsorted(gx, x) - 1, 0, _NG - 2))
    iy = int(np.clip(np.searchsorted(gy, y) - 1, 0, _NG - 2))
    tx = float(np.clip((x - gx[ix]) / (gx[ix + 1] - gx[ix]), 0.0, 1.0))
    ty = float(np.clip((y - gy[iy]) / (gy[iy + 1] - gy[iy]), 0.0, 1.0))
    return (
        (1.0 - ty) * ((1.0 - tx) * M[iy, ix] + tx * M[iy, ix + 1]) +
        ty * ((1.0 - tx) * M[iy + 1, ix] + tx * M[iy + 1, ix + 1])
    )


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)

    # Coarse wide-window weighted ZNCC grid.
    U0, V0, Q0 = _corr_grid(a, b, _W1, _HALF1, _S1, _WIN1, _WSUM1)

    U0 = np.nan_to_num(U0)
    V0 = np.nan_to_num(V0)
    Q0 = np.clip(np.nan_to_num(Q0), 0.0, 4.0)

    # Robust global quadratic is only used to replace gross first-pass failures.
    Mobs = _basis(_GXF, _GYF, _PV1)
    w0 = Q0.ravel() + 0.01
    cu0, cv0 = _fit_poly(Mobs, U0.ravel(), V0.ravel(), w0, iters=5)
    fitU = (Mobs @ cu0).reshape(_NG, _NG)
    fitV = (Mobs @ cv0).reshape(_NG, _NG)

    Umed = nd.median_filter(U0, size=3, mode='nearest')
    Vmed = nd.median_filter(V0, size=3, mode='nearest')
    dist = np.hypot(Umed - fitU, Vmed - fitV)
    repl = (Q0 < 0.0012) | (dist > 5.0)
    Uclean = np.where(repl, fitU, Umed)
    Vclean = np.where(repl, fitV, Vmed)

    # Warp B into A's frame using the cleaned first-pass field.
    Uf = nd.map_coordinates(Uclean, [_YI, _XI], order=1, mode='nearest')
    Vf = nd.map_coordinates(Vclean, [_YI, _XI], order=1, mode='nearest')
    bs = nd.spline_filter(b, order=3, mode='nearest')
    bw = nd.map_coordinates(
        bs, [_YY + Vf, _XX + Uf],
        order=3, prefilter=False, mode='nearest'
    )

    # Small-window residual correlation after image deformation.
    dU, dV, Q1 = _corr_grid(a, bw, _W2, _HALF2, _S2, _WIN2, _WSUM2)
    dU = np.nan_to_num(dU)
    dV = np.nan_to_num(dV)
    Q1 = np.clip(np.nan_to_num(Q1), 0.0, 4.0)

    dUm = nd.median_filter(dU, size=3, mode='nearest')
    dVm = nd.median_filter(dV, size=3, mode='nearest')
    alpha = np.clip(Q1 / 0.02, 0.0, 1.0)
    rU = alpha * dU + (1.0 - alpha) * (0.4 * dUm)
    rV = alpha * dV + (1.0 - alpha) * (0.4 * dVm)

    # Deformed-field total displacement at grid nodes.
    Ufin = Uclean + rU
    Vfin = Vclean + rV

    # Robust local quadratic fit around the centre, using both pass qualities.
    wq = np.sqrt((Q0.ravel() + 0.005) * (Q1.ravel() + 0.005))
    wfit = _SPATIAL * wq + 1e-8
    cu, cv = _fit_poly(MFINAL := _MFINAL, Ufin.ravel(), Vfin.ravel(), wfit, iters=6)

    # Mean over the central 10x10 pixels: coefficients get the discrete variance.
    u0 = float(cu[0] + _VC * (cu[3] + cu[5]))
    v0 = float(cv[0] + _VC * (cv[3] + cv[5]))

    fb_u = float(_center_bilinear(Ufin, _CX, _CX))
    fb_v = float(_center_bilinear(Vfin, _CX, _CX))

    if (not np.isfinite(u0) or not np.isfinite(v0) or
            abs(u0) > 15.0 or abs(v0) > 15.0 or
            abs(u0 - fb_u) > 3.0 or abs(v0 - fb_v) > 3.0):
        return fb_u, fb_v
    return u0, v0
