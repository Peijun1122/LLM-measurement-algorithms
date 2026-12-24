import numpy as np
from scipy import ndimage as nd
from scipy.signal import fftconvolve
from scipy.optimize import minimize

_CX = 63.5
_SCALE = 32.0
_YY, _XX = np.mgrid[:128, :128].astype(float)

_C1 = np.array([24., 34., 44., 54., 64., 74., 84., 94., 104.])
_N1 = 9
_C2 = np.array([34., 44., 54., 64., 74., 84., 94.])
_N2 = 7

def _prep_window(n, taper):
    h = np.ones(n, float)
    t = np.arange(1, taper + 1, dtype=float) / (taper + 1.0)
    ramp = 0.5 * (1.0 - np.cos(np.pi * t))
    h[:taper] = ramp
    h[-taper:] = ramp[::-1]
    W = np.outer(h, h)
    offs = np.arange(n, dtype=float) - (n // 2)
    var = float((h * offs * offs).sum() / h.sum())
    return W, float(W.sum()), var / (_SCALE * _SCALE)

_W1, _WS1, _PV1 = _prep_window(23, 4)
_W2, _WS2, _PV2 = _prep_window(15, 3)

_yy3, _xx3 = np.mgrid[-1:2, -1:2]
_A3 = np.column_stack([
    _xx3.ravel() ** 2, _yy3.ravel() ** 2, (_xx3 * _yy3).ravel(),
    _xx3.ravel(), _yy3.ravel(), np.ones(9)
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

def _corr_grid(a, b, centers, half, search, W, Wsum, store=False):
    w = 2 * half + 1
    side = 2 * search + 1
    nc = len(centers)
    n = nc * nc
    Cs = np.empty((n, side, side), float) if store else None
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

            if store:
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

def _basis(x, y, pv):
    X = (np.asarray(x, float) - _CX) / _SCALE
    Y = (np.asarray(y, float) - _CX) / _SCALE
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
        med = float(np.median(rr))
        scl = max(0.2, 1.5 * med)
        w = np.maximum(wbase, 0.0) / (1.0 + (rr / scl) ** 2)
    return cu, cv

def _bilinear(Ug, Vg, g0, gs, x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ngy, ngx = Ug.shape
    fx = np.clip((x - g0) / gs, 0.0, ngx - 1.0 - 1e-7)
    fy = np.clip((y - g0) / gs, 0.0, ngy - 1.0 - 1e-7)
    ix = np.floor(fx).astype(int)
    iy = np.floor(fy).astype(int)
    tx = fx - ix
    ty = fy - iy

    u = ((1.0 - ty) * ((1.0 - tx) * Ug[iy, ix] + tx * Ug[iy, ix + 1]) +
         ty * ((1.0 - tx) * Ug[iy + 1, ix] + tx * Ug[iy + 1, ix + 1]))
    v = ((1.0 - ty) * ((1.0 - tx) * Vg[iy, ix] + tx * Vg[iy, ix + 1]) +
         ty * ((1.0 - tx) * Vg[iy + 1, ix] + tx * Vg[iy + 1, ix + 1]))
    return u, v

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

def _reg_matrices(N):
    M = N * N
    H1 = np.zeros((M, M), float)
    H2 = np.zeros((M, M), float)

    def ix(i, j):
        return i * N + j

    def add(mat, pairs):
        row = np.zeros(M, float)
        for p, v in pairs:
            row[p] += v
        mat += np.outer(row, row)

    for i in range(N):
        for j in range(N - 1):
            add(H1, [(ix(i, j), 1.0), (ix(i, j + 1), -1.0)])
    for i in range(N - 1):
        for j in range(N):
            add(H1, [(ix(i, j), 1.0), (ix(i + 1, j), -1.0)])

    for i in range(N):
        for j in range(1, N - 1):
            add(H2, [(ix(i, j - 1), 1.0), (ix(i, j), -2.0), (ix(i, j + 1), 1.0)])
    for j in range(N):
        for i in range(1, N - 1):
            add(H2, [(ix(i - 1, j), 1.0), (ix(i, j), -2.0), (ix(i + 1, j), 1.0)])
    for i in range(N - 1):
        for j in range(N - 1):
            add(H2, [(ix(i, j), 1.0), (ix(i + 1, j), -1.0),
                     (ix(i, j + 1), -1.0), (ix(i + 1, j + 1), 1.0)])
    return H1, H2

_H1REG, _H2REG = _reg_matrices(_N2)
_GX2, _GY2 = np.meshgrid(_C2, _C2)
_WSP2 = (np.exp(-((( _GX2 - _CX) ** 2 + (_GY2 - _CX) ** 2) /
                  (2.0 * 27.0 * 27.0))) + 0.08).ravel()

def _opt_residual(Cs, wdata, search):
    n = Cs.shape[0]
    lam1 = 0.00008
    lam2 = 0.00050
    lam0 = 0.00040

    def fun(theta):
        pu = theta[:n]
        pv = theta[n:]
        val, gx, gy = _interp_stack(Cs, pu + search, pv + search)
        data = float((wdata * val).sum())
        ru2 = float(pu @ (_H2REG @ pu) + pv @ (_H2REG @ pv))
        ru1 = float(pu @ (_H1REG @ pu) + pv @ (_H1REG @ pv))
        ru0 = float(pu @ pu + pv @ pv)
        pen = 0.5 * (lam2 * ru2 + lam1 * ru1 + lam0 * ru0)
        obj = data - pen

        gu = wdata * gx - (lam2 * (_H2REG @ pu) + lam1 * (_H1REG @ pu) + lam0 * pu)
        gv = wdata * gy - (lam2 * (_H2REG @ pv) + lam1 * (_H1REG @ pv) + lam0 * pv)
        return -obj, -np.concatenate([gu, gv])

    x0 = np.zeros(2 * n)
    bounds = [(-4.0, 4.0)] * (2 * n)
    res = minimize(
        fun, x0, method='L-BFGS-B', jac=True, bounds=bounds,
        options={'maxiter': 45, 'maxls': 15, 'ftol': 1e-8, 'gtol': 1e-4}
    )
    th = res.x
    if not np.all(np.isfinite(th)):
        return np.zeros(n), np.zeros(n)
    return th[:n], th[n:]

def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)

    _, U1, V1, Q1 = _corr_grid(a, b, _C1, 11, 10, _W1, _WS1, store=False)
    U1 = np.nan_to_num(U1)
    V1 = np.nan_to_num(V1)
    Q1 = np.clip(np.nan_to_num(Q1), 0.0, 2.0)

    M1 = _basis(_GX2.ravel() if False else np.tile(_C1, _N1),
                np.repeat(_C1, _N1), _PV1)
    r2_1 = (np.tile(_C1, _N1) - _CX) ** 2 + (np.repeat(_C1, _N1) - _CX) ** 2
    wsp1 = np.exp(-r2_1 / (2.0 * 28.0 * 28.0)) + 1e-4
    w1 = wsp1 * (Q1 + 0.01)

    cu1, cv1 = _robust_fit(M1, U1, V1, w1)
    predU = M1 @ cu1
    predV = M1 @ cv1

    vc = 8.25 / (_SCALE * _SCALE)
    target = np.array([1.0, 0.0, 0.0, vc, 0.0, vc], float)
    u_glob = float(target @ cu1)
    v_glob = float(target @ cv1)
    if not (np.isfinite(u_glob) and np.isfinite(v_glob)):
        u_glob = float(U1[40])
        v_glob = float(V1[40])

    Ug = U1.reshape(_N1, _N1)
    Vg = V1.reshape(_N1, _N1)
    qg = np.clip(Q1.reshape(_N1, _N1), 0.0, 2.0)
    predUg = predU.reshape(_N1, _N1)
    predVg = predV.reshape(_N1, _N1)

    Um = nd.median_filter(Ug, size=3, mode='nearest')
    Vm = nd.median_filter(Vg, size=3, mode='nearest')

    lowU = (qg < 0.0006) | (~np.isfinite(Ug)) | (np.abs(Ug) > 14.0)
    lowV = (qg < 0.0006) | (~np.isfinite(Vg)) | (np.abs(Vg) > 14.0)
    outU = (~lowU) & (np.abs(Ug - Um) > 6.0)
    outV = (~lowV) & (np.abs(Vg - Vm) > 6.0)

    Uc = np.where(lowU, predUg, Ug)
    Vc = np.where(lowV, predVg, Vg)
    Uc = np.where(outU, Um, Uc)
    Vc = np.where(outV, Vm, Vc)

    bad = lowU | lowV | outU | outV
    wg = np.where(bad, 0.02, qg) + 0.005
    den = nd.gaussian_filter(wg, 0.55, mode='nearest') + 1e-9
    Us = nd.gaussian_filter(Uc * wg, 0.55, mode='nearest') / den
    Vs = nd.gaussian_filter(Vc * wg, 0.55, mode='nearest') / den

    alpha = np.clip(qg / (qg + 0.004), 0.0, 1.0)
    alpha = np.where(lowU | lowV, 0.0, alpha)
    alpha = np.where(outU | outV, 0.25 * alpha, alpha)
    Ugrid = np.clip(alpha * Us + (1.0 - alpha) * predUg, -12.0, 12.0)
    Vgrid = np.clip(alpha * Vs + (1.0 - alpha) * predVg, -12.0, 12.0)

    u_base, v_base = _bilinear(Ugrid, Vgrid, _C1[0], 10.0, _XX, _YY)
    u_base = np.clip(np.nan_to_num(u_base), -12.0, 12.0)
    v_base = np.clip(np.nan_to_num(v_base), -12.0, 12.0)

    bs = nd.spline_filter(b, order=3, mode='nearest')
    bw = nd.map_coordinates(bs, [_YY + v_base, _XX + u_base],
                            order=3, prefilter=False, mode='nearest')

    Cs2, _, _, Q2 = _corr_grid(a, bw, _C2, 7, 5, _W2, _WS2, store=True)
    Q2 = np.clip(np.nan_to_num(Q2), 0.0, 2.0)
    wdata = _WSP2 * (Q2 + 0.005)

    try:
        ru, rv = _opt_residual(Cs2, wdata, 5)
        Ru = ru.reshape(_N2, _N2)
        Rv = rv.reshape(_N2, _N2)

        xc = _XX[59:69, 59:69]
        yc = _YY[59:69, 59:69]
        du, dv = _bilinear(Ru, Rv, _C2[0], 10.0, xc, yc)
        u = float(np.mean(u_base[59:69, 59:69] + du))
        v = float(np.mean(v_base[59:69, 59:69] + dv))
        if (not np.isfinite(u)) or (not np.isfinite(v)) or abs(u) > 15.0 or abs(v) > 15.0:
            return u_glob, v_glob
        return u, v
    except Exception:
        return u_glob, v_glob
