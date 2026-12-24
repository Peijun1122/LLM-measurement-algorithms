import numpy as np
from scipy import ndimage as nd
from scipy.signal import fftconvolve
from scipy.optimize import minimize

_CX = 63.5
_SCALE = 32.0
_CENTERS = np.array([24., 34., 44., 54., 64., 74., 84., 94., 104.])
_NG = _CENTERS.size
_GX, _GY = np.meshgrid(_CENTERS, _CENTERS)
_GXF = _GX.ravel()
_GYF = _GY.ravel()
_R2 = (_GXF - _CX) ** 2 + (_GYF - _CX) ** 2

_YY, _XX = np.mgrid[:128, :128].astype(float)


def _make_window(n, taper):
    h = np.ones(n, float)
    t = np.arange(1, taper + 1, dtype=float) / (taper + 1.0)
    ramp = 0.5 * (1.0 - np.cos(np.pi * t))
    h[:taper] = ramp
    h[-taper:] = ramp[::-1]
    return h


def _prep_window(n, taper):
    h = _make_window(n, taper)
    W = np.outer(h, h)
    offs = np.arange(n, dtype=float) - (n // 2)
    var = float((h * offs * offs).sum() / h.sum())
    return W, float(W.sum()), var / (_SCALE * _SCALE)


_W1, _WS1, _PV1 = _prep_window(23, 4)
_W2, _WS2, _PV2 = _prep_window(17, 3)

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


def _corr_surfaces(a, b, W, Wsum, half, search):
    w = 2 * half + 1
    side = 2 * search + 1
    n = _NG * _NG
    Cs = np.empty((n, side, side), float)
    U = np.zeros(n, float)
    V = np.zeros(n, float)
    Q = np.zeros(n, float)

    k = 0
    for iy in range(_NG):
        cy = int(_CENTERS[iy])
        for ix in range(_NG):
            cx = int(_CENTERS[ix])
            P0 = a[cy - half:cy + half + 1, cx - half:cx + half + 1]
            pm = float((P0 * W).sum()) / Wsum
            P = (P0 - pm) * W
            pn = float(np.sqrt((P * P).sum())) + 1e-12

            Qwin = b[cy - half - search:cy + half + search + 1,
                     cx - half - search:cx + half + search + 1]
            corr = fftconvolve(Qwin, P[::-1, ::-1], mode='valid')
            S1 = _box_sums(Qwin, w)
            S2 = _box_sums(Qwin * Qwin, w)
            Eq = np.maximum(S2 - S1 * S1 / float(w * w), 1e-9)
            C = corr / (np.sqrt(Eq) * pn + 1e-12)

            Cs[k] = C
            py, px = np.unravel_index(np.argmax(C), C.shape)
            cmax = float(C[py, px])
            sx, sy = _subpixel(C, py, px)
            U[k] = float(px - search) + sx
            V[k] = float(py - search) + sy

            tmp = C.copy()
            y0, y1 = max(0, py - 2), min(side, py + 3)
            x0, x1 = max(0, px - 2), min(side, px + 3)
            tmp[y0:y1, x0:x1] = -1e9
            c2 = float(tmp.max())
            uni = float(np.clip((cmax - c2) / (max(cmax, 0.05) + 1e-9), 0.0, 1.0))
            q = max(cmax, 0.0) ** 2 * (0.2 + 0.8 * uni)
            if py == 0 or py == side - 1 or px == 0 or px == side - 1:
                q *= 0.05
            Q[k] = q
            k += 1
    return Cs, U, V, Q


def _basis(x, y, pv, cubic=False):
    X = (np.asarray(x, float) - _CX) / _SCALE
    Y = (np.asarray(y, float) - _CX) / _SCALE
    cols = [
        np.ones_like(X), X, Y,
        X * X + pv, X * Y, Y * Y + pv
    ]
    if cubic:
        cols += [
            X * X * X + 3.0 * X * pv,
            X * X * Y + Y * pv,
            X * Y * Y + X * pv,
            Y * Y * Y + 3.0 * Y * pv
        ]
    return np.column_stack(cols)


def _robust_fit(M, u, v, wbase, iters=7):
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
            swt = np.sqrt(np.maximum(w, 0.0))
            sol, *_ = np.linalg.lstsq(
                M * swt[:, None],
                np.column_stack([u * swt, v * swt]),
                rcond=None
            )
            cu, cv = sol[:, 0], sol[:, 1]
        ru = M @ cu - u
        rv = M @ cv - v
        rr = np.sqrt(ru * ru + rv * rv)
        med = float(np.median(rr))
        scl = max(0.2, 1.5 * med)
        w = np.maximum(wbase, 0.0) / (1.0 + (rr / scl) ** 2)
    return cu, cv


def _catmull(f):
    f2 = f * f
    f3 = f2 * f
    w0 = -0.5 * f + f2 - 0.5 * f3
    w1 = 1.0 - 2.5 * f2 + 1.5 * f3
    w2 = 0.5 * f + 2.0 * f2 - 1.5 * f3
    w3 = -0.5 * f2 + 0.5 * f3
    d0 = -0.5 + 2.0 * f - 1.5 * f2
    d1 = -5.0 * f + 4.5 * f2
    d2 = 0.5 + 4.0 * f - 4.5 * f2
    d3 = -f + 1.5 * f2
    return np.column_stack([w0, w1, w2, w3]), np.column_stack([d0, d1, d2, d3])


def _interp_stack(Cs, x, y):
    n, H, W = Cs.shape
    lo = 1.0
    hi = H - 2.0 - 1e-7
    x = np.clip(np.nan_to_num(x), lo, hi)
    y = np.clip(np.nan_to_num(y), lo, hi)
    ix = np.floor(x).astype(int)
    iy = np.floor(y).astype(int)
    fx = x - ix
    fy = y - iy
    wx, dwx = _catmull(fx)
    wy, dwy = _catmull(fy)
    idx = np.arange(n)
    val = np.zeros(n)
    gx = np.zeros(n)
    gy = np.zeros(n)
    for a in range(4):
        ya = iy + a - 1
        wya = wy[:, a]
        dwya = dwy[:, a]
        for b in range(4):
            vals = Cs[idx, ya, ix + b - 1]
            val += wya * wx[:, b] * vals
            gx += wya * dwx[:, b] * vals
            gy += dwya * wx[:, b] * vals
    return val, gx, gy


def _optimize_surfaces(Cs, M, wbase, init_u, init_v, anchor_u, anchor_v,
                       search, reg_vec, reg_scale, anchor_lam, bounds):
    npar = M.shape[1]
    ncomp = len(init_u)
    w = np.maximum(np.asarray(wbase, float), 0.0)
    rv = np.asarray(reg_vec, float)

    def fun(theta):
        cu = theta[:npar]
        cv = theta[npar:]
        pu = M @ cu
        pv = M @ cv
        val, gx, gy = _interp_stack(Cs, pu + search, pv + search)

        obj = float((w * val).sum())
        pen = reg_scale * (float(np.sum(rv * cu * cu)) +
                           float(np.sum(rv * cv * cv)))
        du_a = pu - anchor_u
        dv_a = pv - anchor_v
        anc = anchor_lam * float(np.sum(w * (du_a * du_a + dv_a * dv_a)))
        obj -= pen + anc

        gcu = M.T @ (w * gx) - 2.0 * reg_scale * rv * cu
        gcv = M.T @ (w * gy) - 2.0 * reg_scale * rv * cv
        gcu -= 2.0 * anchor_lam * (M.T @ (w * du_a))
        gcv -= 2.0 * anchor_lam * (M.T @ (w * dv_a))

        grad = np.concatenate([gcu, gcv])
        return -obj, -grad

    x0 = np.concatenate([init_u, init_v])
    res = minimize(
        fun, x0, method='L-BFGS-B', jac=True, bounds=bounds,
        options={'maxiter': 70, 'maxls': 20, 'ftol': 1e-9, 'gtol': 1e-5}
    )
    th = res.x
    if not np.all(np.isfinite(th)):
        return np.concatenate([init_u, init_v])
    return th


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)

    # Stage 1: full ZNCC correlation surfaces and continuous quadratic fit.
    Cs1, U1, V1, Q1 = _corr_surfaces(a, b, _W1, _WS1, 11, 10)
    U1 = np.nan_to_num(U1)
    V1 = np.nan_to_num(V1)
    Q1 = np.clip(np.nan_to_num(Q1), 0.0, 2.0)

    M1 = _basis(_GXF, _GYF, _PV1, cubic=False)
    wsp1 = np.exp(-_R2 / (2.0 * 28.0 * 28.0)) + 1e-4
    w1_peak = wsp1 * (Q1 + 0.01)
    cu1_0, cv1_0 = _robust_fit(M1, U1, V1, w1_peak)

    anchor_u = M1 @ cu1_0
    anchor_v = M1 @ cv1_0
    regv1 = np.array([0.004, 0.01, 0.01, 0.03, 0.02, 0.03], float)
    bnd1 = [(-12.0, 12.0)] * 12
    th1 = _optimize_surfaces(
        Cs1, M1, w1_peak, cu1_0, cv1_0, anchor_u, anchor_v,
        10, regv1, 0.01 * max(float(w1_peak.sum()), 1.0), 0.004, bnd1
    )
    cu1 = th1[:6]
    cv1 = th1[6:12]
    if (not np.all(np.isfinite(cu1))) or (not np.all(np.isfinite(cv1))):
        cu1, cv1 = cu1_0, cv1_0

    # Warp B into A's frame using the continuous quadratic field.
    Xf = (_XX - _CX) / _SCALE
    Yf = (_YY - _CX) / _SCALE
    uf = (cu1[0] + cu1[1] * Xf + cu1[2] * Yf +
          cu1[3] * Xf * Xf + cu1[4] * Xf * Yf + cu1[5] * Yf * Yf)
    vf = (cv1[0] + cv1[1] * Xf + cv1[2] * Yf +
          cv1[3] * Xf * Xf + cv1[4] * Xf * Yf + cv1[5] * Yf * Yf)
    uf = np.clip(np.nan_to_num(uf), -12.0, 12.0)
    vf = np.clip(np.nan_to_num(vf), -12.0, 12.0)
    bs = nd.spline_filter(b, order=3, mode='nearest')
    bw = nd.map_coordinates(bs, [_YY + vf, _XX + uf],
                            order=3, prefilter=False, mode='nearest')

    # Stage 2: small-window residual surfaces, continuous cubic correction.
    Cs2, U2, V2, Q2 = _corr_surfaces(a, bw, _W2, _WS2, 8, 5)
    U2 = np.nan_to_num(U2)
    V2 = np.nan_to_num(V2)
    Q2 = np.clip(np.nan_to_num(Q2), 0.0, 2.0)

    M2 = _basis(_GXF, _GYF, _PV2, cubic=True)
    wsp2 = np.exp(-_R2 / (2.0 * 25.0 * 25.0)) + 1e-4
    w2 = wsp2 * (Q2 + 0.02)
    zero6 = np.zeros(10, float)
    regv2 = np.array([
        0.01, 0.015, 0.015, 0.04, 0.03, 0.04,
        0.45, 0.45, 0.45, 0.45
    ], float)
    bnd2 = [(-8.0, 8.0)] * 6 + [(-5.0, 5.0)] * 4 + \
           [(-8.0, 8.0)] * 6 + [(-5.0, 5.0)] * 4
    th2 = _optimize_surfaces(
        Cs2, M2, w2, zero6, zero6, np.zeros(len(w2)), np.zeros(len(w2)),
        5, regv2, 0.02 * max(float(w2.sum()), 1.0), 0.008, bnd2
    )
    cu2 = th2[:10]
    cv2 = th2[10:20]
    if (not np.all(np.isfinite(cu2))) or (not np.all(np.isfinite(cv2))):
        cu2 = np.zeros(10)
        cv2 = np.zeros(10)

    # Combine underlying polynomials and evaluate central 10x10 mean.
    VC = 8.25 / (_SCALE * _SCALE)
    target = np.array([1.0, 0.0, 0.0, VC, 0.0, VC,
                       0.0, 0.0, 0.0, 0.0], float)
    cu_tot = np.concatenate([cu1 + cu2[:6], cu2[6:10]])
    cv_tot = np.concatenate([cv1 + cv2[:6], cv2[6:10]])
    u = float(target @ cu_tot)
    v = float(target @ cv_tot)

    # Safe fallback to the robust correlation fit.
    u_fb = float((np.array([1.0, 0.0, 0.0, VC, 0.0, VC]) @ cu1_0))
    v_fb = float((np.array([1.0, 0.0, 0.0, VC, 0.0, VC]) @ cv1_0))
    if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 15.0 or abs(v) > 15.0:
        return u_fb, v_fb
    return u, v
