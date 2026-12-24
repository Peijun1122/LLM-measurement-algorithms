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
_VER = 3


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

            tmp = C.copy()
            y0 = max(0, py - 2)
            y1 = min(C.shape[0], py + 3)
            x0 = max(0, px - 2)
            x1 = min(C.shape[1], px + 3)
            tmp[y0:y1, x0:x1] = -1e9
            c2 = float(tmp.max())
            uni = float(np.clip((cmax - c2) / (max(cmax, 0.05) + 1e-9), 0.0, 1.0))
            cm = max(cmax, 0.02)
            q = (cm * cm) * (0.2 + 0.8 * uni)
            if py == 0 or py == C.shape[0] - 1 or px == 0 or px == C.shape[1] - 1:
                q *= 0.05
            Ql[iy, ix] = q
    return U, V, Ql


def _design_matrix():
    gx, gy = np.meshgrid(_GRID, _GRID)
    x = (gx.ravel() - _CX) / _SCALE
    y = (gy.ravel() - _CX) / _SCALE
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
        scl = max(0.2, 1.5 * med)
        w = np.maximum(wbase, 0.0) / (1.0 + (rr / scl) ** 2)
    return cu, cv


def _base_field(coef, x, y):
    X = (np.asarray(x, float) - _CX) / _SCALE
    Y = (np.asarray(y, float) - _CX) / _SCALE
    return (coef[0] + coef[1] * X + coef[2] * Y +
            coef[3] * X * X + coef[4] * X * Y + coef[5] * Y * Y)


def _bilinear_grid(U, V, x, y):
    g0 = _GRID[0]
    gs = _GRID[1] - _GRID[0]
    fx = np.clip((np.asarray(x, float) - g0) / gs, 0.0, _NG - 1.000001)
    fy = np.clip((np.asarray(y, float) - g0) / gs, 0.0, _NG - 1.000001)
    ix = np.floor(fx).astype(int)
    iy = np.floor(fy).astype(int)
    tx = fx - ix
    ty = fy - iy
    uu = ((1.0 - ty) * ((1.0 - tx) * U[iy, ix] + tx * U[iy, ix + 1]) +
          ty * ((1.0 - tx) * U[iy + 1, ix] + tx * U[iy + 1, ix + 1]))
    vv = ((1.0 - ty) * ((1.0 - tx) * V[iy, ix] + tx * V[iy, ix + 1]) +
          ty * ((1.0 - tx) * V[iy + 1, ix] + tx * V[iy + 1, ix + 1]))
    return uu, vv


def _noise_sigma(img):
    med = float(np.median(img))
    return 1.4826 * float(np.median(np.abs(img - med))) + 1e-9


def _find_particles(img, sig, rmax, cap, thr=2.4):
    mx = nd.maximum_filter(img, size=3, mode='nearest')
    mask = (img == mx) & (img > thr * sig)
    yy, xx = np.nonzero(mask)
    if yy.size == 0:
        return np.zeros((0, 2), float), np.zeros(0, float)

    keep = (yy >= 3) & (yy <= 124) & (xx >= 3) & (xx <= 124)
    r2 = (xx - _CX) ** 2 + (yy - _CX) ** 2
    keep &= r2 <= rmax * rmax
    yy = yy[keep]
    xx = xx[keep]
    if yy.size == 0:
        return np.zeros((0, 2), float), np.zeros(0, float)

    h = img[yy, xx].astype(float)
    if yy.size > cap:
        order = np.argsort(-h)[:cap]
        yy = yy[order]
        xx = xx[order]
        h = h[order]

    n = yy.size
    cols = []
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            cols.append(img[yy + dy, xx + dx])
    vals = np.column_stack(cols).reshape(n, 5, 5)

    # Noise-floor clipping and squared weights suppress pixel-locking and noise tails.
    ww = np.maximum(vals - 0.5 * sig, 0.0) ** 2
    sw = ww.sum(axis=(1, 2)) + 1e-12
    c = np.arange(-2, 3, dtype=float)
    wx = (ww * c[None, None, :]).sum(axis=(1, 2))
    wy = (ww * c[None, :, None]).sum(axis=(1, 2))
    sx = np.clip(wx / sw, -0.75, 0.75)
    sy = np.clip(wy / sw, -0.75, 0.75)

    pos = np.column_stack([xx.astype(float) + sx, yy.astype(float) + sy])
    return pos, h


def _match_particles(pa, pred, pb, radius):
    nA = pa.shape[0]
    nB = pb.shape[0]
    if nA == 0 or nB == 0:
        return np.zeros(0, int), np.zeros(0, int)
    dx = pred[:, 0:1] - pb[None, :, 0]
    dy = pred[:, 1:2] - pb[None, :, 1]
    D2 = dx * dx + dy * dy
    jb = np.argmin(D2, axis=1)
    ia = np.argmin(D2, axis=0)
    rows = np.arange(nA)
    best = D2[rows, jb]
    mutual = (ia[jb] == rows)
    keep = mutual & (best <= radius * radius)
    return rows[keep], jb[keep]


def _fit_local_residual(xm, ym, ru, rv, w0):
    S = 24.0
    xr = (xm - _CX) / S
    yr = (ym - _CX) / S
    M = np.column_stack([
        np.ones_like(xr), xr, yr,
        xr * xr, xr * yr, yr * yr
    ])
    reg_diag = np.array([1e-5, 0.004, 0.004, 0.03, 0.04, 0.03], float)
    w = np.maximum(w0, 0.0).copy()
    cu = np.zeros(6)
    cv = np.zeros(6)
    w_fit = w

    for it in range(7):
        w_fit = w
        sw = float(w.sum()) + 1e-12
        H = M.T @ (M * w[:, None]) + np.diag(reg_diag * sw)
        rhs = np.column_stack([M.T @ (w * ru), M.T @ (w * rv)])
        try:
            sol = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            swt = np.sqrt(np.maximum(w, 0.0))
            sol, *_ = np.linalg.lstsq(
                M * swt[:, None],
                np.column_stack([ru * swt, rv * swt]),
                rcond=None
            )
        cu, cv = sol[:, 0], sol[:, 1]
        rr = np.sqrt((M @ cu - ru) ** 2 + (M @ cv - rv) ** 2)
        med = float(np.median(rr))
        scl = max(0.10, 1.5 * med)
        if it < 6:
            w = np.maximum(w0, 0.0) / (1.0 + (rr / scl) ** 2)

    var_r = 8.25 / (S * S)
    target = np.array([1.0, 0.0, 0.0, var_r, 0.0, var_r])
    corr_u = float(target @ cu)
    corr_v = float(target @ cv)

    rr = np.sqrt((M @ cu - ru) ** 2 + (M @ cv - rv) ** 2)
    medrr = float(np.median(rr))
    s1 = float(np.sum(w_fit))
    s2 = float(np.sum(w_fit * w_fit)) + 1e-12
    neff = (s1 * s1) / s2 if s1 > 0.0 else 0.0
    return corr_u, corr_v, neff, medrr


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)

    U, V, Ql = _grid_corr(a, b)
    U = np.nan_to_num(U)
    V = np.nan_to_num(V)
    Ql = np.clip(np.nan_to_num(Ql), 0.0, 4.0)

    # Base correlation estimate: window-convolution corrected robust quadratic.
    wbase = _SPATIAL_W * (Ql.ravel() + 1e-5)
    cu, cv = _robust_fit(_M_DESIGN, U.ravel(), V.ravel(), wbase)
    u0 = float(_TARGET @ cu)
    v0 = float(_TARGET @ cv)

    fallback_u = float(U[_NG // 2, _NG // 2])
    fallback_v = float(V[_NG // 2, _NG // 2])
    if not (np.isfinite(u0) and np.isfinite(v0)) or abs(u0) > 15.0 or abs(v0) > 15.0:
        return fallback_u, fallback_v

    # Cleaned nonparametric local-correlation seed field for particle prediction.
    Um = nd.median_filter(U, size=3, mode='nearest')
    Vm = nd.median_filter(V, size=3, mode='nearest')
    badU = ((Ql < 0.0015) | (np.abs(U - Um) > 5.0) |
            ~np.isfinite(U) | (np.abs(U) > 15.0))
    badV = ((Ql < 0.0015) | (np.abs(V - Vm) > 5.0) |
            ~np.isfinite(V) | (np.abs(V) > 15.0))
    Uc = np.where(badU, Um, U)
    Vc = np.where(badV, Vm, V)

    try:
        siga = _noise_sigma(a)
        sigb = _noise_sigma(b)

        pa, ha = _find_particles(a, siga, 50.0, 1100, 2.4)
        pb, hb = _find_particles(b, sigb, 61.0, 1300, 2.4)
        if pa.shape[0] < 4 or pb.shape[0] < 4:
            return u0, v0

        up, vp = _bilinear_grid(Uc, Vc, pa[:, 0], pa[:, 1])
        up = np.clip(np.nan_to_num(up), -12.0, 12.0)
        vp = np.clip(np.nan_to_num(vp), -12.0, 12.0)
        pred = np.column_stack([pa[:, 0] + up, pa[:, 1] + vp])

        ia, jj = _match_particles(pa, pred, pb, 4.5)
        if ia.size < 6:
            ia, jj = _match_particles(pa, pred, pb, 6.0)
        if ia.size < 5:
            return u0, v0

        xm = pa[ia, 0]
        ym = pa[ia, 1]
        du = pb[jj, 0] - xm
        dv = pb[jj, 1] - ym

        # Reject obviously wrong matches using a broad displacement sanity bound.
        ok = ((np.abs(du) < 15.0) & (np.abs(dv) < 15.0) &
              np.isfinite(du) & np.isfinite(dv))
        if np.sum(ok) < 5:
            return u0, v0
        xm, ym, du, dv = xm[ok], ym[ok], du[ok], dv[ok]
        ha_s = ha[ia[ok]]
        hb_s = hb[jj[ok]]

        qa = np.clip((ha_s / siga - 2.4) / 4.0, 0.08, 1.0)
        qb = np.clip((hb_s / sigb - 2.4) / 4.0, 0.08, 1.0)
        qpeak = np.minimum(qa, qb)

        # Adaptive kernel width: pool more particles when dim/sparse, sharpen in shear.
        rr_center = np.hypot(xm - _CX, ym - _CX)
        n40 = int(np.sum(rr_center <= 40.0))
        hband = 40.0 * np.sqrt(22.0 / max(n40, 8))
        hband = float(np.clip(hband, 17.0, 30.0))
        wsp = np.exp(-(rr_center * rr_center) / (2.0 * hband * hband))
        w0 = wsp * (0.15 + 0.85 * qpeak)

        bu = _base_field(cu, xm, ym)
        bv = _base_field(cv, xm, ym)
        ru = du - bu
        rv = dv - bv

        corr_u, corr_v, neff, medrr = _fit_local_residual(xm, ym, ru, rv, w0)
        if not (np.isfinite(corr_u) and np.isfinite(corr_v)):
            return u0, v0

        alpha = neff / (neff + 6.0)
        alpha *= 1.0 / (1.0 + (medrr / 0.85) ** 2)

        cmag = float(np.hypot(corr_u, corr_v))
        if cmag > 4.0 and cmag > 0.0:
            fac = 4.0 / cmag
            corr_u *= fac
            corr_v *= fac

        u = u0 + alpha * corr_u
        v = v0 + alpha * corr_v
        if (not (np.isfinite(u) and np.isfinite(v)) or
                abs(u) > 15.0 or abs(v) > 15.0):
            return u0, v0
        return float(u), float(v)
    except Exception:
        return u0, v0
