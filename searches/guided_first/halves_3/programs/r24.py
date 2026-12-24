import numpy as np
from scipy import ndimage as nd
from scipy.optimize import minimize

_CX = 63.5
_SCALE = 32.0

_CENTERS = np.array([24., 34., 44., 54., 64., 74., 84., 94., 104.])
_C3 = np.array([40., 48., 56., 64., 72., 80., 88.])
_NG = _CENTERS.size

_YY, _XX = np.mgrid[:128, :128].astype(float)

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


def _prep_window(n, taper):
    h = _make_window(n, taper)
    W = np.outer(h, h)
    offs = np.arange(n, dtype=float) - (n // 2)
    var = float((h * offs * offs).sum() / h.sum())
    return W, float(W.sum()), var / (_SCALE * _SCALE)


_W1, _WS1, _PV1 = _prep_window(23, 4)
_W2, _WS2, _PV2 = _prep_window(17, 3)
_W3, _WS3, _PV3 = _prep_window(13, 3)
_VC = 8.25 / (_SCALE * _SCALE)


def _prep(F, G):
    D = np.asarray(F, float) - np.asarray(G, float)
    return nd.gaussian_filter(D, 0.7) - nd.gaussian_filter(D, 2.2)


def _box_sums_stack(Q, w):
    S = np.zeros((Q.shape[0], Q.shape[1] + 1, Q.shape[2] + 1), float)
    S[:, 1:, 1:] = Q.cumsum(axis=2).cumsum(axis=1)
    return (S[:, w:, w:] - S[:, :-w, w:]
            - S[:, w:, :-w] + S[:, :-w, :-w])


def _subpixel(C, py, px):
    n = C.shape[0]
    if 0 < py < n - 1 and 0 < px < n - 1:
        vals = C[py - 1:py + 2, px - 1:px + 2].ravel()
        a, b, c, d, e, _ = _QP @ vals
        det = 4.0 * a * b - c * c
        if a < -1e-9 and b < -1e-9 and det > 1e-10:
            sx = (-2.0 * b * d + c * e) / det
            sy = (c * d - 2.0 * a * e) / det
            if abs(sx) <= 0.85 and abs(sy) <= 0.85:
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
    q = w + 2 * search
    nc = len(centers)
    n = nc * nc

    Qs = np.empty((n, q, q), float)
    Ps = np.empty((n, w, w), float)
    pn = np.ones(n, float)

    k = 0
    for cyf in centers:
        cy = int(round(float(cyf)))
        for cxf in centers:
            cx = int(round(float(cxf)))
            P0 = a[cy - half:cy + half + 1, cx - half:cx + half + 1]
            pm = float((P0 * W).sum()) / Wsum
            P = (P0 - pm) * W
            Ps[k] = P
            pn[k] = float(np.sqrt((P * P).sum())) + 1e-12

            Qwin = b[cy - half - search:cy + half + search + 1,
                     cx - half - search:cx + half + search + 1]
            Qs[k] = Qwin
            k += 1

    FQ = np.fft.rfft2(Qs, s=(q, q), axes=(-2, -1))
    FP = np.fft.rfft2(Ps, s=(q, q), axes=(-2, -1))
    corr = np.fft.irfft2(FQ * np.conj(FP), s=(q, q), axes=(-2, -1))
    corr = corr[:, :side, :side]

    S1 = _box_sums_stack(Qs, w)
    S2 = _box_sums_stack(Qs * Qs, w)
    Eq = np.maximum(S2 - S1 * S1 / float(w * w), 1e-9)
    C = corr / (np.sqrt(Eq) * pn[:, None, None] + 1e-12)

    U = np.zeros(n, float)
    V = np.zeros(n, float)
    Q = np.zeros(n, float)
    for k in range(n):
        Ck = C[k]
        py, px = np.unravel_index(int(np.argmax(Ck)), Ck.shape)
        cmax = float(Ck[py, px])
        sx, sy = _subpixel(Ck, py, px)
        U[k] = float(px - search) + sx
        V[k] = float(py - search) + sy

        tmp = Ck.copy()
        y0, y1 = max(0, py - 2), min(side, py + 3)
        x0, x1 = max(0, px - 2), min(side, px + 3)
        tmp[y0:y1, x0:x1] = -1e9
        c2 = float(tmp.max())
        uni = float(np.clip((cmax - c2) / (max(cmax, 0.05) + 1e-9), 0.0, 1.0))
        qv = max(cmax, 0.0) ** 2 * (0.2 + 0.8 * uni)
        if py == 0 or py == side - 1 or px == 0 or px == side - 1:
            qv *= 0.06
        Q[k] = qv
    return C, U, V, Q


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
        med = float(np.median(rr)) if rr.size else 0.0
        scl = max(0.22, 1.5 * med)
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
    for ai in range(4):
        ya = iy + ai - 1
        wya = wy[:, ai]
        dwya = dwy[:, ai]
        for bi in range(4):
            vals = Cs[idx, ya, ix + bi - 1]
            val += wya * wx[:, bi] * vals
            gx += wya * dwx[:, bi] * vals
            gy += dwya * wx[:, bi] * vals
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
        du_a = pu - anchor_u
        dv_a = pv - anchor_v
        anc = anchor_lam * float(np.sum(w * (du_a * du_a + dv_a * dv_a)))
        obj -= pen + anc

        gcu = M.T @ (w * gx) - 2.0 * reg_scale * rv * cu
        gcv = M.T @ (w * gy) - 2.0 * reg_scale * rv * cv
        gcu -= 2.0 * anchor_lam * (M.T @ (w * du_a))
        gcv -= 2.0 * anchor_lam * (M.T @ (w * dv_a))
        return -obj, -np.concatenate([gcu, gcv])

    x0 = np.concatenate([init_u, init_v])
    res = minimize(
        fun, x0, method='L-BFGS-B', jac=True, bounds=bounds,
        options={'maxiter': maxiter, 'maxls': 18, 'ftol': 1e-8, 'gtol': 2e-5}
    )
    th = res.x
    if not np.all(np.isfinite(th)):
        return np.concatenate([init_u, init_v])
    return th


def _eval_poly(c, X, Y):
    n = len(c)
    out = c[0] + c[1] * X + c[2] * Y
    if n >= 6:
        out = out + c[3] * X * X + c[4] * X * Y + c[5] * Y * Y
    if n >= 10:
        out = (out + c[6] * X * X * X +
               c[7] * X * X * Y + c[8] * X * Y * Y +
               c[9] * Y * Y * Y)
    return out


def _wmedian(vals, weights):
    if vals.size == 0:
        return 1e3
    order = np.argsort(vals)
    cw = np.cumsum(np.maximum(weights[order], 0.0))
    if cw[-1] <= 0.0:
        return float(np.median(vals))
    k = int(np.searchsorted(cw, 0.5 * cw[-1]))
    return float(vals[order[min(k, vals.size - 1)]])


def _fallback(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)
    F = np.conj(np.fft.fft2(a)) * np.fft.fft2(b)
    C = np.fft.fftshift(np.fft.ifft2(F / (np.abs(F) + 1e-9)).real)
    j, i = np.unravel_index(C.argmax(), C.shape)
    return float(i - 64), float(j - 64)


def estimate(A, B, G):
    try:
        a = _prep(A, G)
        b = _prep(B, G)

        Cs1, U1, V1, Q1 = _corr_surfaces(a, b, _CENTERS, 11, 10, _W1, _WS1)
        U1 = np.nan_to_num(U1)
        V1 = np.nan_to_num(V1)
        Q1 = np.clip(np.nan_to_num(Q1), 0.0, 2.0)

        gx, gy = np.meshgrid(_CENTERS, _CENTERS)
        gxf, gyf = gx.ravel(), gy.ravel()
        r2 = (gxf - _CX) ** 2 + (gyf - _CX) ** 2

        M1 = _basis(gxf, gyf, _PV1, cubic=False)
        wsp1 = np.exp(-r2 / (2.0 * 28.0 * 28.0)) + 1e-4
        w1 = wsp1 * (Q1 + 0.01)

        cu1_0, cv1_0, _ = _robust_fit(M1, U1, V1, w1)
        if not (np.all(np.isfinite(cu1_0)) and np.all(np.isfinite(cv1_0))):
            i = int(np.argmax(Q1))
            return float(U1[i]), float(V1[i])

        regv1 = np.array([0.004, 0.010, 0.010, 0.030, 0.020, 0.030], float)
        sw1 = max(float(w1.sum()), 1.0)
        th1 = _optimize_surfaces(
            Cs1, M1, w1, cu1_0, cv1_0, M1 @ cu1_0, M1 @ cv1_0,
            10, regv1, 0.010 * sw1, 0.004, [(-12.0, 12.0)] * 12, 46
        )
        cu1, cv1 = th1[:6], th1[6:12]
        if not (np.all(np.isfinite(cu1)) and np.all(np.isfinite(cv1))):
            cu1, cv1 = cu1_0, cv1_0

        Xf = (_XX - _CX) / _SCALE
        Yf = (_YY - _CX) / _SCALE

        uf1 = np.clip(np.nan_to_num(_eval_poly(cu1, Xf, Yf)), -12.0, 12.0)
        vf1 = np.clip(np.nan_to_num(_eval_poly(cv1, Xf, Yf)), -12.0, 12.0)
        bs = nd.spline_filter(b, order=3, mode='nearest')
        bw1 = nd.map_coordinates(bs, [_YY + vf1, _XX + uf1],
                                 order=3, prefilter=False, mode='nearest')

        Cs2, U2, V2, Q2 = _corr_surfaces(a, bw1, _CENTERS, 8, 5, _W2, _WS2)
        U2 = np.nan_to_num(U2)
        V2 = np.nan_to_num(V2)
        Q2 = np.clip(np.nan_to_num(Q2), 0.0, 2.0)

        M2 = _basis(gxf, gyf, _PV2, cubic=True)
        wsp2 = np.exp(-r2 / (2.0 * 25.0 * 25.0)) + 1e-4
        w2 = wsp2 * (Q2 + 0.02)
        zero10 = np.zeros(10, float)
        zero_n = np.zeros(_NG * _NG, float)

        regv2 = np.array([
            0.010, 0.015, 0.015, 0.040, 0.030, 0.040,
            0.450, 0.450, 0.450, 0.450
        ], float)
        sw2 = max(float(w2.sum()), 1.0)
        bnd2 = [(-8.0, 8.0)] * 6 + [(-5.0, 5.0)] * 4 + \
               [(-8.0, 8.0)] * 6 + [(-5.0, 5.0)] * 4
        th2 = _optimize_surfaces(
            Cs2, M2, w2, zero10, zero10, zero_n, zero_n,
            5, regv2, 0.020 * sw2, 0.008, bnd2, 38
        )
        cu2, cv2 = th2[:10], th2[10:20]
        if not (np.all(np.isfinite(cu2)) and np.all(np.isfinite(cv2))):
            cu2 = zero10.copy()
            cv2 = zero10.copy()

        # Signal-aware stage-2 stability gate: complementary patch subsets
        # estimate independent cubic residuals.  Noise-like residuals are
        # shrunk, while a large consistent central correction is preserved.
        try:
            ix2 = np.tile(np.arange(_NG), _NG)
            iy2 = np.repeat(np.arange(_NG), _NG)
            even2 = ((ix2 + iy2) % 2) == 0
            odd2 = ~even2
            cuE2, cvE2, _ = _robust_fit(M2[even2], U2[even2], V2[even2],
                                        w2[even2], iters=5)
            cuO2, cvO2, _ = _robust_fit(M2[odd2], U2[odd2], V2[odd2],
                                        w2[odd2], iters=5)
            t2 = np.array([1.0, 0.0, 0.0, _VC, 0.0, _VC, 0.0, 0.0, 0.0, 0.0])
            d2 = float(np.hypot(float(t2 @ cuE2) - float(t2 @ cuO2),
                                float(t2 @ cvE2) - float(t2 @ cvO2)))
            c2u = float(t2 @ cu2)
            c2v = float(t2 @ cv2)
            c2mag = float(np.hypot(c2u, c2v))
            excess = max(d2 - 0.15, 0.0)
            if np.isfinite(excess) and excess > 0.0:
                beta2 = (c2mag * c2mag) / (
                    c2mag * c2mag + 0.60 * excess * excess + 0.005
                )
                beta2 = float(np.clip(beta2, 0.22, 1.0))
                cu2 = cu2 * beta2
                cv2 = cv2 * beta2
        except Exception:
            pass

        target12 = np.array([1.0, 0.0, 0.0, _VC, 0.0, _VC, 0.0, 0.0, 0.0, 0.0], float)
        cu12 = np.zeros(10)
        cv12 = np.zeros(10)
        cu12[:6] += cu1
        cv12[:6] += cv1
        cu12 += cu2
        cv12 += cv2
        u12 = float(target12 @ cu12)
        v12 = float(target12 @ cv12)
        if not (np.isfinite(u12) and np.isfinite(v12)) or abs(u12) > 15.0 or abs(v12) > 15.0:
            i = int(np.argmax(Q1))
            return float(U1[i]), float(V1[i])

        uf12 = np.clip(np.nan_to_num(
            _eval_poly(cu1, Xf, Yf) + _eval_poly(cu2, Xf, Yf)), -14.0, 14.0)
        vf12 = np.clip(np.nan_to_num(
            _eval_poly(cv1, Xf, Yf) + _eval_poly(cv2, Xf, Yf)), -14.0, 14.0)
        bw2 = nd.map_coordinates(bs, [_YY + vf12, _XX + uf12],
                                 order=3, prefilter=False, mode='nearest')

        Cs3, U3, V3, Q3 = _corr_surfaces(a, bw2, _C3, 6, 3, _W3, _WS3)
        U3 = np.nan_to_num(U3)
        V3 = np.nan_to_num(V3)
        Q3 = np.clip(np.nan_to_num(Q3), 0.0, 2.0)

        x3, y3 = np.meshgrid(_C3, _C3)
        x3f, y3f = x3.ravel(), y3.ravel()
        r23 = (x3f - _CX) ** 2 + (y3f - _CX) ** 2
        M3 = _basis(x3f, y3f, _PV3, cubic=False)
        wsp3 = np.exp(-r23 / (2.0 * 18.0 * 18.0)) + 0.006
        w3base = wsp3 * (Q3 + 0.008)

        cu3_0, cv3_0, w3r = _robust_fit(M3, U3, V3, w3base)
        if not (np.all(np.isfinite(cu3_0)) and np.all(np.isfinite(cv3_0))):
            return float(u12), float(v12)

        regv3 = np.array([0.020, 0.035, 0.035, 0.110, 0.080, 0.110], float)
        sw3 = max(float(w3base.sum()), 1.0)
        th3 = _optimize_surfaces(
            Cs3, M3, w3base, cu3_0, cv3_0, M3 @ cu3_0, M3 @ cv3_0,
            3, regv3, 0.030 * sw3, 0.010, [(-3.0, 3.0)] * 12, 26
        )
        cu3, cv3 = th3[:6], th3[6:12]
        if not (np.all(np.isfinite(cu3)) and np.all(np.isfinite(cv3))):
            cu3, cv3 = cu3_0, cv3_0

        t3 = np.array([1.0, 0.0, 0.0, _VC, 0.0, _VC], float)
        ru = float(t3 @ cu3)
        rv = float(t3 @ cv3)
        ru0 = float(t3 @ cu3_0)
        rv0 = float(t3 @ cv3_0)

        ix = np.tile(np.arange(_C3.size), _C3.size)
        iy = np.repeat(np.arange(_C3.size), _C3.size)
        even = ((ix + iy) % 2) == 0
        odd = ~even

        cuE, cvE, _ = _robust_fit(M3[even], U3[even], V3[even],
                                  w3base[even], iters=5)
        cuO, cvO, _ = _robust_fit(M3[odd], U3[odd], V3[odd],
                                  w3base[odd], iters=5)
        split_d = float(np.hypot(float(t3 @ cuE) - float(t3 @ cuO),
                                 float(t3 @ cvE) - float(t3 @ cvO)))

        rr = np.sqrt((M3 @ cu3 - U3) ** 2 + (M3 @ cv3 - V3) ** 2)
        medrr = _wmedian(rr, w3r)
        swr = float(np.sum(np.maximum(w3r, 0.0)))
        agree = float(np.hypot(ru - ru0, rv - rv0))

        rmag = float(np.hypot(ru, rv))
        noise = 0.80 * split_d
        snr_factor = (rmag * rmag) / (rmag * rmag + noise * noise + 0.0004)

        alpha = 1.0 / (1.0 + (medrr / 0.62) ** 2)
        alpha *= swr / (swr + 2.2)
        alpha *= 1.0 / (1.0 + (agree / 0.90) ** 2)
        alpha *= snr_factor
        alpha *= 0.90

        if rmag > 1.5:
            fac = 1.5 / rmag
            ru *= fac
            rv *= fac

        u = u12 + alpha * ru
        v = v12 + alpha * rv
        if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 15.0 or abs(v) > 15.0:
            return float(u12), float(v12)
        return float(u), float(v)
    except Exception:
        return _fallback(A, B, G)
