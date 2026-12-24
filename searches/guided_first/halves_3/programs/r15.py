import numpy as np
from scipy import ndimage as nd
from scipy.signal import fftconvolve
from scipy.optimize import minimize

_CX = 63.5
_YY, _XX = np.mgrid[:128, :128].astype(float)

# Global correlation grid (wide context) and local residual grid (near centre).
_CG = np.array([25., 36., 47., 58., 69., 80., 91., 102.])
_CL = np.array([40., 48., 56., 64., 72., 80., 88.])
_NG = _CG.size
_NL = _CL.size

_SG = 32.0
_SL = 26.0
_VCG = 8.25 / (_SG * _SG)
_VCL = 8.25 / (_SL * _SL)

_yy3, _xx3 = np.mgrid[-1:2, -1:2]
_A3 = np.column_stack([
    _xx3.ravel() ** 2, _yy3.ravel() ** 2, (_xx3 * _yy3).ravel(),
    _xx3.ravel(), _yy3.ravel(), np.ones(9)
])
_QP = np.linalg.pinv(_A3)


def _make_window(n, taper):
    h = np.ones(n, float)
    t = np.arange(1, taper + 1, dtype=float) / (taper + 1.0)
    ramp = 0.5 * (1.0 - np.cos(np.pi * t))
    h[:taper] = ramp
    h[-taper:] = ramp[::-1]
    return h


def _prep_window(n, taper, scale):
    h = _make_window(n, taper)
    W = np.outer(h, h)
    offs = np.arange(n, dtype=float) - (n // 2)
    var = float((h * offs * offs).sum() / h.sum())
    return W, float(W.sum()), var / (scale * scale)


_WG, _WSG, _PVG = _prep_window(23, 4, _SG)
_WL, _WSL, _PVL = _prep_window(17, 3, _SL)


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


def _corr_surfaces(a, b, centers, half, search, W, Wsum):
    w = 2 * half + 1
    side = 2 * search + 1
    nc = len(centers)
    n = nc * nc
    Cs = np.empty((n, side, side), float)
    U = np.zeros(n, float)
    V = np.zeros(n, float)
    Q = np.zeros(n, float)

    k = 0
    for cyf in centers:
        cy = int(round(cyf))
        for cxf in centers:
            cx = int(round(cxf))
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
                q *= 0.06
            Q[k] = q
            k += 1
    return Cs, U, V, Q


def _basis(x, y, pv, scale):
    X = (np.asarray(x, float) - _CX) / scale
    Y = (np.asarray(y, float) - _CX) / scale
    return np.column_stack([
        np.ones_like(X), X, Y,
        X * X + pv, X * Y, Y * Y + pv
    ])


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
            sw = np.sqrt(np.maximum(w, 0.0))
            sol, *_ = np.linalg.lstsq(
                M * sw[:, None], np.column_stack([u * sw, v * sw]), rcond=None
            )
            cu, cv = sol[:, 0], sol[:, 1]

        ru = M @ cu - u
        rv = M @ cv - v
        rr = np.sqrt(ru * ru + rv * rv)
        med = float(np.median(rr)) if rr.size else 0.0
        scl = max(0.20, 1.5 * med)
        w = np.maximum(wbase, 0.0) / (1.0 + (rr / scl) ** 2)
    return cu, cv, w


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
    wx, dwx = _catmull(x - ix)
    wy, dwy = _catmull(y - iy)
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
                       search, reg_vec, reg_scale, anchor_lam, bounds, maxiter):
    npar = M.shape[1]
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
        du = pu - anchor_u
        dv = pv - anchor_v
        anc = anchor_lam * float(np.sum(w * (du * du + dv * dv)))
        obj -= pen + anc

        gcu = M.T @ (w * gx) - 2.0 * reg_scale * rv * cu
        gcv = M.T @ (w * gy) - 2.0 * reg_scale * rv * cv
        gcu -= 2.0 * anchor_lam * (M.T @ (w * du))
        gcv -= 2.0 * anchor_lam * (M.T @ (w * dv))
        return -obj, -np.concatenate([gcu, gcv])

    x0 = np.concatenate([init_u, init_v])
    res = minimize(
        fun, x0, method='L-BFGS-B', jac=True, bounds=bounds,
        options={'maxiter': maxiter, 'maxls': 18, 'ftol': 1e-9, 'gtol': 1e-5}
    )
    th = res.x
    if not np.all(np.isfinite(th)):
        return np.concatenate([init_u, init_v])
    return th


def _eval_quad(c, x, y, scale):
    X = (np.asarray(x, float) - _CX) / scale
    Y = (np.asarray(y, float) - _CX) / scale
    return (c[0] + c[1] * X + c[2] * Y +
            c[3] * X * X + c[4] * X * Y + c[5] * Y * Y)


def _weighted_median(vals, w):
    if vals.size == 0:
        return 1.0
    order = np.argsort(vals)
    cw = np.cumsum(np.maximum(w[order], 0.0))
    if cw[-1] <= 0.0:
        return float(np.median(vals))
    k = int(np.searchsorted(cw, 0.5 * cw[-1]))
    return float(vals[order[min(k, vals.size - 1)]])


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)

    # Stage 1: wide-context continuous-surface global quadratic field.
    Cs1, U1, V1, Q1 = _corr_surfaces(a, b, _CG, 11, 10, _WG, _WSG)
    U1 = np.nan_to_num(U1)
    V1 = np.nan_to_num(V1)
    Q1 = np.clip(np.nan_to_num(Q1), 0.0, 2.0)

    gx, gy = np.meshgrid(_CG, _CG)
    gxf, gyf = gx.ravel(), gy.ravel()
    r2g = (gxf - _CX) ** 2 + (gyf - _CX) ** 2
    M1 = _basis(gxf, gyf, _PVG, _SG)
    wsp1 = np.exp(-r2g / (2.0 * 30.0 * 30.0)) + 1e-5
    w1 = wsp1 * (Q1 + 0.008)

    cu1_0, cv1_0, _ = _robust_fit(M1, U1, V1, w1)
    if not (np.all(np.isfinite(cu1_0)) and np.all(np.isfinite(cv1_0))):
        i = int(np.argmax(Q1))
        return float(U1[i]), float(V1[i])

    anchor_u = M1 @ cu1_0
    anchor_v = M1 @ cv1_0
    reg1 = np.array([0.004, 0.010, 0.010, 0.030, 0.020, 0.030], float)
    sw1 = max(float(w1.sum()), 1.0)
    th1 = _optimize_surfaces(
        Cs1, M1, w1, cu1_0, cv1_0, anchor_u, anchor_v,
        10, reg1, 0.010 * sw1, 0.004, [(-12.0, 12.0)] * 12, 45
    )
    cu1, cv1 = th1[:6], th1[6:12]
    if not (np.all(np.isfinite(cu1)) and np.all(np.isfinite(cv1))):
        cu1, cv1 = cu1_0, cv1_0

    target_g = np.array([1.0, 0.0, 0.0, _VCG, 0.0, _VCG], float)
    u_glob = float(target_g @ cu1)
    v_glob = float(target_g @ cv1)
    if not (np.isfinite(u_glob) and np.isfinite(v_glob)) or \
            abs(u_glob) > 14.0 or abs(v_glob) > 14.0:
        return float(U1[int(np.argmax(Q1))]), float(V1[int(np.argmax(Q1))])

    # Warp B into A's frame with the global quadratic field.
    uf = np.clip(np.nan_to_num(_eval_quad(cu1, _XX, _YY, _SG)), -12.0, 12.0)
    vf = np.clip(np.nan_to_num(_eval_quad(cv1, _XX, _YY, _SG)), -12.0, 12.0)
    bs = nd.spline_filter(b, order=3, mode='nearest')
    bw = nd.map_coordinates(bs, [_YY + vf, _XX + uf],
                            order=3, prefilter=False, mode='nearest')

    try:
        # Stage 2: local residual correlation surfaces around the centre.
        Cs2, U2, V2, Q2 = _corr_surfaces(a, bw, _CL, 8, 5, _WL, _WSL)
        U2 = np.nan_to_num(U2)
        V2 = np.nan_to_num(V2)
        Q2 = np.clip(np.nan_to_num(Q2), 0.0, 2.0)

        lx, ly = np.meshgrid(_CL, _CL)
        lxf, lyf = lx.ravel(), ly.ravel()
        r2l = (lxf - _CX) ** 2 + (lyf - _CX) ** 2
        M2 = _basis(lxf, lyf, _PVL, _SL)
        wsp2 = np.exp(-r2l / (2.0 * 23.0 * 23.0)) + 0.012
        w2 = wsp2 * (Q2 + 0.010)

        cu2_0, cv2_0, w2f = _robust_fit(M2, U2, V2, w2)
        if not (np.all(np.isfinite(cu2_0)) and np.all(np.isfinite(cv2_0))):
            return u_glob, v_glob

        anchor2_u = M2 @ cu2_0
        anchor2_v = M2 @ cv2_0
        reg2 = np.array([0.003, 0.008, 0.008, 0.035, 0.030, 0.035], float)
        sw2 = max(float(w2.sum()), 1.0)
        bnd2 = [(-8.0, 8.0), (-5.0, 5.0), (-5.0, 5.0),
                (-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0)] * 2
        th2 = _optimize_surfaces(
            Cs2, M2, w2, cu2_0, cv2_0, anchor2_u, anchor2_v,
            5, reg2, 0.015 * sw2, 0.006, bnd2, 40
        )
        cu2, cv2 = th2[:6], th2[6:12]
        if not (np.all(np.isfinite(cu2)) and np.all(np.isfinite(cv2))):
            cu2, cv2 = cu2_0, cv2_0

        target_l = np.array([1.0, 0.0, 0.0, _VCL, 0.0, _VCL], float)
        ru_opt = float(target_l @ cu2)
        rv_opt = float(target_l @ cv2)
        ru_init = float(target_l @ cu2_0)
        rv_init = float(target_l @ cv2_0)

        # Keep the continuous optimizer close to the robust local peak fit.
        du = ru_opt - ru_init
        dv = rv_opt - rv_init
        dmag = float(np.hypot(du, dv))
        if dmag > 1.5:
            ru_opt = ru_init + du * (1.5 / dmag)
            rv_opt = rv_init + dv * (1.5 / dmag)

        # Confidence: quality/amount of local evidence and local quadratic consistency.
        rr = np.sqrt((M2 @ cu2 - U2) ** 2 + (M2 @ cv2 - V2) ** 2)
        medrr = _weighted_median(rr, w2f)
        sumw = float(w2f.sum())
        alpha = 1.0 / (1.0 + (medrr / 0.60) ** 2)
        alpha *= float(np.clip(sumw / 1.5, 0.0, 1.0))
        alpha *= 0.95

        rmag = float(np.hypot(ru_opt, rv_opt))
        if rmag > 4.0:
            fac = 4.0 / rmag
            ru_opt *= fac
            rv_opt *= fac

        u = u_glob + alpha * ru_opt
        v = v_glob + alpha * rv_opt
        if not (np.isfinite(u) and np.isfinite(v)) or \
                abs(u) > 15.0 or abs(v) > 15.0:
            return u_glob, v_glob
        return float(u), float(v)
    except Exception:
        return u_glob, v_glob
