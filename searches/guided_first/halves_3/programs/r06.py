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
            Ql[iy, ix] = (cm * cm) * (0.2 + 0.8 * uni)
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


def _robust_fit(M, u, v, wbase):
    npar = M.shape[1]
    eye = np.eye(npar)
    w = np.maximum(np.asarray(wbase, float), 0.0).copy()
    cu = np.zeros(npar)
    cv = np.zeros(npar)

    for _ in range(7):
        H = M.T @ (M * w[:, None])
        tr = float(np.trace(H))
        H2 = H + eye * (1e-4 * tr / npar + 1e-12)
        rhs = np.column_stack([M.T @ (w * u), M.T @ (w * v)])
        try:
            sol = np.linalg.solve(H2, rhs)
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
        scl = max(0.25, 1.5 * med)
        w = np.maximum(wbase, 0.0) / (1.0 + (rr / scl) ** 2)
    return cu, cv


def _field(coef, x, y):
    X = (np.asarray(x, float) - _CX) / _SCALE
    Y = (np.asarray(y, float) - _CX) / _SCALE
    return (coef[0] + coef[1] * X + coef[2] * Y +
            coef[3] * X * X + coef[4] * X * Y + coef[5] * Y * Y)


def _noise_sigma(img):
    med = float(np.median(img))
    return 1.4826 * float(np.median(np.abs(img - med))) + 1e-9


def _find_peaks(img, sig, rmax, cap, thr_k=2.6):
    mx = nd.maximum_filter(img, size=3, mode='nearest')
    mask = (img == mx) & (img > thr_k * sig)
    yy, xx = np.nonzero(mask)
    if yy.size == 0:
        return np.zeros((0, 2), float), np.zeros(0, float)

    keep = (yy >= 2) & (yy <= 125) & (xx >= 2) & (xx <= 125)
    r2 = (xx - _CX) ** 2 + (yy - _CX) ** 2
    keep &= r2 <= rmax * rmax
    yy = yy[keep]
    xx = xx[keep]
    if yy.size == 0:
        return np.zeros((0, 2), float), np.zeros(0, float)

    h = img[yy, xx]
    if yy.size > cap:
        order = np.argsort(-h)[:cap]
        yy = yy[order]
        xx = xx[order]
        h = h[order]

    cols = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cols.append(img[yy + dy, xx + dx])
    vals = np.column_stack(cols)
    co = vals @ _QP.T
    a, b, c, d, e = co[:, 0], co[:, 1], co[:, 2], co[:, 3], co[:, 4]
    det = 4.0 * a * b - c * c
    ok = (a < -1e-9) & (b < -1e-9) & (det > 1e-10)

    sx = np.zeros(yy.size)
    sy = np.zeros(yy.size)
    if np.any(ok):
        sx[ok] = np.clip((-2.0 * b[ok] * d[ok] + c[ok] * e[ok]) / det[ok], -0.65, 0.65)
        sy[ok] = np.clip((c[ok] * d[ok] - 2.0 * a[ok] * e[ok]) / det[ok], -0.65, 0.65)

    # Separable fallback for slightly non-quadratic peaks.
    bad = ~ok
    if np.any(bad):
        c0 = vals[bad, 4]
        denx = vals[bad, 3] - 2.0 * c0 + vals[bad, 5]
        deny = vals[bad, 1] - 2.0 * c0 + vals[bad, 7]
        bx = np.zeros(c0.size)
        by = np.zeros(c0.size)
        mx_ok = denx < -1e-12
        my_ok = deny < -1e-12
        bx[mx_ok] = np.clip(0.5 * (vals[bad, 3][mx_ok] - vals[bad, 5][mx_ok]) / denx[mx_ok], -0.6, 0.6)
        by[my_ok] = np.clip(0.5 * (vals[bad, 1][my_ok] - vals[bad, 7][my_ok]) / deny[my_ok], -0.6, 0.6)
        sx[bad] = bx
        sy[bad] = by

    pos = np.column_stack([xx + sx, yy + sy])
    return pos, h


def _fit_particle_residual(xm, ym, ru, rv, w0):
    xr = (xm - _CX) / 24.0
    yr = (ym - _CX) / 24.0
    M = np.column_stack([
        np.ones_like(xr), xr, yr,
        xr * xr, xr * yr, yr * yr
    ])
    reg_diag = np.array([1e-5, 0.005, 0.005, 0.04, 0.06, 0.04], float)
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
            sol, *_ = np.linalg.lstsq(M * swt[:, None],
                                      np.column_stack([ru * swt, rv * swt]),
                                      rcond=None)
        cu, cv = sol[:, 0], sol[:, 1]
        rr = np.sqrt((M @ cu - ru) ** 2 + (M @ cv - rv) ** 2)
        med = float(np.median(rr))
        scl = max(0.12, 1.5 * med)
        if it < 6:
            w = np.maximum(w0, 0.0) / (1.0 + (rr / scl) ** 2)

    var_r = 8.25 / (24.0 * 24.0)
    target = np.array([1.0, 0.0, 0.0, var_r, 0.0, var_r])
    corr_u = float(target @ cu)
    corr_v = float(target @ cv)

    rr = np.sqrt((M @ cu - ru) ** 2 + (M @ cv - rv) ** 2)
    order = np.argsort(rr)
    cw = np.cumsum(np.maximum(w_fit[order], 0.0))
    if cw[-1] > 0.0:
        k = int(np.searchsorted(cw, 0.5 * cw[-1]))
        medrr = float(rr[order[min(k, rr.size - 1)]])
    else:
        medrr = 1e3

    s1 = float(np.sum(w_fit))
    s2 = float(np.sum(w_fit * w_fit)) + 1e-12
    neff = (s1 * s1) / s2 if s1 > 0.0 else 0.0
    return corr_u, corr_v, neff, medrr


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)

    U, V, Ql = _grid_corr(a, b)
    u_obs = U.ravel()
    v_obs = V.ravel()
    wbase = _SPATIAL_W * (Ql.ravel() + 1e-5)

    cu, cv = _robust_fit(_M_DESIGN, u_obs, v_obs, wbase)
    u0 = float(_TARGET @ cu)
    v0 = float(_TARGET @ cv)
    fb_u = float(U[_NG // 2, _NG // 2])
    fb_v = float(V[_NG // 2, _NG // 2])

    if not (np.isfinite(u0) and np.isfinite(v0)) or abs(u0) > 12.0 or abs(v0) > 12.0:
        return fb_u, fb_v

    # Particle-level residual estimate, used only as a continuously shrunk correction.
    try:
        siga = _noise_sigma(a)
        sigb = _noise_sigma(b)
        pa, ha = _find_peaks(a, siga, 48.0, 650, 2.6)
        pb, hb = _find_peaks(b, sigb, 57.0, 900, 2.6)
        if pa.shape[0] < 4 or pb.shape[0] < 4:
            return u0, v0

        ub = _field(cu, pa[:, 0], pa[:, 1])
        vb = _field(cv, pa[:, 0], pa[:, 1])
        mag = np.hypot(ub, vb)
        sc = np.where(mag > 10.0, 10.0 / np.maximum(mag, 1e-9), 1.0)
        pred = np.column_stack([pa[:, 0] + ub * sc, pa[:, 1] + vb * sc])

        dx = pred[:, 0][:, None] - pb[:, 0][None, :]
        dy = pred[:, 1][:, None] - pb[:, 1][None, :]
        D2 = dx * dx + dy * dy

        rows = np.arange(pa.shape[0])
        jb = np.argmin(D2, axis=1)
        best = D2[rows, jb]
        ib = np.argmin(D2, axis=0)
        mutual = (ib[jb] == rows)
        keep = mutual & (best <= 3.0 * 3.0)

        ia = rows[keep]
        if ia.size < 4:
            return u0, v0
        jj = jb[keep]

        ru = (pb[jj, 0] - pa[ia, 0]) - ub[ia]
        rv = (pb[jj, 1] - pa[ia, 1]) - vb[ia]
        xm = pa[ia, 0]
        ym = pa[ia, 1]

        qa = np.clip((ha[ia] / siga - 2.6) / 5.0, 0.08, 1.0)
        qb = np.clip((hb[jj] / sigb - 2.6) / 5.0, 0.08, 1.0)
        qpeak = np.minimum(qa, qb)
        r2 = (xm - _CX) ** 2 + (ym - _CX) ** 2
        wsp = np.exp(-r2 / (2.0 * 27.0 * 27.0))
        w0 = wsp * (0.15 + 0.85 * qpeak)

        corr_u, corr_v, neff, medrr = _fit_particle_residual(xm, ym, ru, rv, w0)
        if not (np.isfinite(corr_u) and np.isfinite(corr_v)):
            return u0, v0

        alpha = neff / (neff + 7.0)
        alpha *= 1.0 / (1.0 + (medrr / 0.75) ** 2)

        cmag = float(np.hypot(corr_u, corr_v))
        if cmag > 1.5 and cmag > 0.0:
            fac = 1.5 / cmag
            corr_u *= fac
            corr_v *= fac

        u = u0 + alpha * corr_u
        v = v0 + alpha * corr_v
        if not (np.isfinite(u) and np.isfinite(v)) or abs(u) > 12.0 or abs(v) > 12.0:
            return u0, v0
        return float(u), float(v)
    except Exception:
        return u0, v0
