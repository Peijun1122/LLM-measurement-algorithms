import numpy as np
from scipy import ndimage as nd
from scipy.signal import fftconvolve

_CX = 63.5
_CENT = np.array([25., 38., 51., 64., 77., 90., 103.])
_NG = 7
_C0 = 25.0
_DS = 13.0
_SCALE = 32.0
_CSH = np.array([-6., -4., -2., 0., 2., 4., 6.], float)
_FARR = np.array([-2., -1., 0., 1., 2.], float)

_YY, _XX = np.mgrid[:128, :128].astype(float)

# 3x3 quadratic fit used for correlation-peak refinement.
_yy3, _xx3 = np.mgrid[-1:2, -1:2]
_A3 = np.column_stack([
    _xx3.ravel() ** 2, _yy3.ravel() ** 2, (_xx3 * _yy3).ravel(),
    _xx3.ravel(), _yy3.ravel(), np.ones(9)
])
_QP = np.linalg.pinv(_A3)

# 5x5 Gaussian-weighted patch for particle template matching.
_pdy, _pdx = np.mgrid[-2:3, -2:3]
_PDY = _pdy.ravel().astype(float)
_PDX = _pdx.ravel().astype(float)
_WP = np.exp(-(_PDY * _PDY + _PDX * _PDX) / (2.0 * 1.30 * 1.30))
_WP /= _WP.sum()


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
_offs = np.arange(23, dtype=float) - 11.0
_PV = float((_h1 * _offs * _offs).sum() / _h1.sum()) / (_SCALE * _SCALE)


def _prep(F, G):
    D = np.asarray(F, float) - np.asarray(G, float)
    return nd.gaussian_filter(D, 0.7) - nd.gaussian_filter(D, 2.2)


def _box_sums(A, w):
    S = np.zeros((A.shape[0] + 1, A.shape[1] + 1), float)
    S[1:, 1:] = A.cumsum(0).cumsum(1)
    return S[w:, w:] - S[:-w, w:] - S[w:, :-w] + S[:-w, :-w]


def _subpixel_2d_single(C, py, px):
    n = C.shape[0]
    if 0 < py < n - 1 and 0 < px < n - 1:
        vals = C[py - 1:py + 2, px - 1:px + 2].ravel()
        co = _QP @ vals
        a, b, c, d, e = co[:5]
        det = 4.0 * a * b - c * c
        if a < -1e-9 and b < -1e-9 and det > 1e-10:
            sx = (-2.0 * b * d + c * e) / det
            sy = (c * d - 2.0 * a * e) / det
            if abs(sx) <= 0.9 and abs(sy) <= 0.9:
                return float(np.clip(sx, -0.85, 0.85)), float(np.clip(sy, -0.85, 0.85))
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


def _grid_correlation(a, b):
    U = np.zeros((_NG, _NG), float)
    V = np.zeros((_NG, _NG), float)
    Q = np.zeros((_NG, _NG), float)
    half = 11
    search = 10
    w = 23
    for iy, cyf in enumerate(_CENT):
        cy = int(cyf)
        for ix, cxf in enumerate(_CENT):
            cx = int(cxf)
            P0 = a[cy - half:cy + half + 1, cx - half:cx + half + 1]
            pm = float((P0 * _H).sum()) / _HSUM
            P = (P0 - pm) * _H
            pn = float(np.sqrt((P * P).sum())) + 1e-12
            Qwin = b[cy - half - search:cy + half + search + 1,
                     cx - half - search:cx + half + search + 1]
            corr = fftconvolve(Qwin, P[::-1, ::-1], mode='valid')
            S1 = _box_sums(Qwin, w)
            S2 = _box_sums(Qwin * Qwin, w)
            Eq = np.maximum(S2 - S1 * S1 / float(w * w), 1e-9)
            C = corr / (np.sqrt(Eq) * pn + 1e-12)
            py, px = np.unravel_index(np.argmax(C), C.shape)
            cmax = float(C[py, px])
            sx, sy = _subpixel_2d_single(C, py, px)
            U[iy, ix] = float(px - search) + sx
            V[iy, ix] = float(py - search) + sy
            tmp = C.copy()
            y0, y1 = max(0, py - 2), min(C.shape[0], py + 3)
            x0, x1 = max(0, px - 2), min(C.shape[1], px + 3)
            tmp[y0:y1, x0:x1] = -1e9
            c2 = float(tmp.max())
            uni = float(np.clip((cmax - c2) / (max(cmax, 0.05) + 1e-9), 0.0, 1.0))
            q = max(cmax, 0.0) ** 2 * (0.2 + 0.8 * uni)
            if py == 0 or py == C.shape[0] - 1 or px == 0 or px == C.shape[1] - 1:
                q *= 0.05
            Q[iy, ix] = q
    return U, V, Q


def _grid_basis(x, y, with_pv=True):
    X = (np.asarray(x, float) - _CX) / _SCALE
    Y = (np.asarray(y, float) - _CX) / _SCALE
    if with_pv:
        return np.column_stack([
            np.ones_like(X), X, Y,
            X * X + _PV, X * Y, Y * Y + _PV
        ])
    return np.column_stack([
        np.ones_like(X), X, Y,
        X * X, X * Y, Y * Y
    ])


def _robust_fit(M, u, v, wbase, reg_vec, iters=6):
    n = M.shape[0]
    p = M.shape[1]
    w = np.maximum(np.asarray(wbase, float), 0.0).copy()
    sw0 = float(w.sum()) + 1e-12
    reg = np.asarray(reg_vec, float) * sw0
    cu = np.zeros(p)
    cv = np.zeros(p)
    for _ in range(iters):
        H = M.T @ (M * w[:, None]) + np.diag(reg)
        rhs = np.column_stack([M.T @ (w * u), M.T @ (w * v)])
        try:
            sol = np.linalg.solve(H, rhs)
            cu, cv = sol[:, 0], sol[:, 1]
        except np.linalg.LinAlgError:
            swt = np.sqrt(np.maximum(w, 0.0))
            sol, *_ = np.linalg.lstsq(
                M * swt[:, None], np.column_stack([u * swt, v * swt]), rcond=None
            )
            cu, cv = sol[:, 0], sol[:, 1]
        ru = M @ cu - u
        rv = M @ cv - v
        rr = np.sqrt(ru * ru + rv * rv)
        med = float(np.median(rr)) if rr.size else 0.0
        scl = max(0.18, 1.5 * med)
        w = np.maximum(wbase, 0.0) / (1.0 + (rr / scl) ** 2)
    return cu, cv, w


def _bilinear_regular(F, g0, gs, x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ngy, ngx = F.shape
    fx = np.clip((x - g0) / gs, 0.0, ngx - 1.0 - 1e-7)
    fy = np.clip((y - g0) / gs, 0.0, ngy - 1.0 - 1e-7)
    ix = np.floor(fx).astype(int)
    iy = np.floor(fy).astype(int)
    tx = fx - ix
    ty = fy - iy
    return ((1.0 - ty) * ((1.0 - tx) * F[iy, ix] + tx * F[iy, ix + 1]) +
            ty * ((1.0 - tx) * F[iy + 1, ix] + tx * F[iy + 1, ix + 1]))


def _noise_sigma(img):
    med = float(np.median(img))
    return 1.4826 * float(np.median(np.abs(img - med))) + 1e-9


def _find_particles(img, sig, rmax=40.0, cap=430):
    mx = nd.maximum_filter(img, size=3, mode='nearest')
    mask = (img == mx) & (img > 2.3 * sig)
    yy, xx = np.nonzero(mask)
    if yy.size == 0:
        return np.zeros(0, float), np.zeros(0, float), np.zeros(0, float)
    keep = (yy >= 4) & (yy <= 123) & (xx >= 4) & (xx <= 123)
    r2 = (xx - _CX) ** 2 + (yy - _CX) ** 2
    keep &= r2 <= rmax * rmax
    yy, xx = yy[keep], xx[keep]
    if yy.size == 0:
        return np.zeros(0, float), np.zeros(0, float), np.zeros(0, float)
    h = img[yy, xx].astype(float)
    if yy.size > cap:
        order = np.argsort(-h)[:cap]
        yy, xx, h = yy[order], xx[order], h[order]
    cols = []
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            cols.append(img[yy + dy, xx + dx])
    vals = np.column_stack(cols).reshape(yy.size, 5, 5)
    ww = np.maximum(vals - 0.45 * sig, 0.0) ** 2
    sw = ww.sum(axis=(1, 2)) + 1e-12
    cc = np.arange(-2, 3, dtype=float)
    wx = (ww * cc[None, None, :]).sum(axis=(1, 2))
    wy = (ww * cc[None, :, None]).sum(axis=(1, 2))
    sx = np.clip(wx / sw, -0.8, 0.8)
    sy = np.clip(wy / sw, -0.8, 0.8)
    return xx.astype(float) + sx, yy.astype(float) + sy, h


def _sample_bilinear(img, y, x):
    yc = np.clip(y, 0.0, 126.999)
    xc = np.clip(x, 0.0, 126.999)
    iy = yc.astype(np.intp)
    ix = xc.astype(np.intp)
    fy = yc - iy
    fx = xc - ix
    return ((1.0 - fy) * (1.0 - fx) * img[iy, ix] +
            (1.0 - fy) * fx * img[iy, ix + 1] +
            fy * (1.0 - fx) * img[iy + 1, ix] +
            fy * fx * img[iy + 1, ix + 1])


def _corr_at(base_y, base_x, sy, sx, Tc, varT, w):
    yy = base_y + sy
    xx = base_x + sx
    vals = _sample_bilinear(_B_IMG, yy, xx)
    bm = vals @ w
    bc = vals - bm[:, None]
    varb = (bc * bc) @ w
    cov = (bc * Tc) @ w
    den = np.sqrt(np.maximum(varT * varb, 1e-18))
    C = cov / den
    cy = base_y[:, 12] + sy
    cx = base_x[:, 12] + sx
    valid = ((cy >= 2.0) & (cy <= 125.0) &
             (cx >= 2.0) & (cx <= 125.0) &
             (varb > 1e-10) & (varT > 1e-10))
    return np.where(valid, C, -1.0)


def _peak_stats(C, score, step):
    N, H, Wd = C.shape
    sf = score.reshape(N, -1)
    arg = np.argmax(sf, axis=1)
    py = arg // Wd
    px = arg % Wd
    ii = np.arange(N)
    cmax = C[ii, py, px]
    interior = (py > 0) & (py < H - 1) & (px > 0) & (px < Wd - 1)
    pys = np.clip(py, 1, H - 2)
    pxs = np.clip(px, 1, Wd - 2)

    vals = np.empty((N, 9), float)
    k = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            vals[:, k] = C[ii, pys + dy, pxs + dx]
            k += 1
    co = vals @ _QP.T
    a, b, c, d, e = co[:, 0], co[:, 1], co[:, 2], co[:, 3], co[:, 4]
    det = 4.0 * a * b - c * c
    ok = interior & (a < -1e-9) & (b < -1e-9) & (det > 1e-10)
    x0 = np.zeros(N)
    y0 = np.zeros(N)
    if np.any(ok):
        x0[ok] = np.clip((-2.0 * b[ok] * d[ok] + c[ok] * e[ok]) / det[ok], -1.0, 1.0)
        y0[ok] = np.clip((c[ok] * d[ok] - 2.0 * a[ok] * e[ok]) / det[ok], -1.0, 1.0)

    bad = interior & ~ok
    if np.any(bad):
        c0 = C[ii, pys, pxs]
        lx = C[ii, pys, pxs - 1]
        rx = C[ii, pys, pxs + 1]
        ly = C[ii, pys - 1, pxs]
        ry = C[ii, pys + 1, pxs]
        denx = lx - 2.0 * c0 + rx
        deny = ly - 2.0 * c0 + ry
        bx = np.zeros(N)
        by = np.zeros(N)
        mx = bad & (denx < -1e-12)
        my = bad & (deny < -1e-12)
        bx[mx] = np.clip(0.5 * (lx[mx] - rx[mx]) / denx[mx], -0.8, 0.8)
        by[my] = np.clip(0.5 * (ly[my] - ry[my]) / deny[my], -0.8, 0.8)
        x0[bad] = bx[bad]
        y0[bad] = by[bad]

    Cf = C.reshape(N, -1)
    c2 = np.full(N, -1e9)
    for py0 in range(H):
        for px0 in range(Wd):
            sel = np.where((py == py0) & (px == px0))[0]
            if sel.size == 0:
                continue
            mask = np.ones((H, Wd), bool)
            mask[max(0, py0 - 1):min(H, py0 + 2),
                 max(0, px0 - 1):min(Wd, px0 + 2)] = False
            c2[sel] = Cf[sel][:, mask.ravel()].max(axis=1)
    uni = np.clip((cmax - c2) / (np.maximum(cmax, 0.05) + 1e-9), 0.0, 1.0)
    uni = np.where(np.isfinite(uni), uni, 0.0)
    return py, px, cmax, uni, interior, x0 * step, y0 * step


_B_IMG = None


def _local_refine(px, py, du1, dv1, q1, valid1, up, vp):
    n = px.size
    refu = up.copy()
    refv = vp.copy()
    idx = np.where(valid1)[0]
    m = idx.size
    if m < 4:
        return refu, refv
    dx = px[:, None] - px[idx][None, :]
    dy = py[:, None] - py[idx][None, :]
    d2 = dx * dx + dy * dy
    sloc = float(np.clip(10.0 * np.sqrt(240.0 / max(float(m), 20.0)), 8.0, 18.0))
    W = np.exp(-d2 / (2.0 * sloc * sloc)) * np.maximum(q1[idx], 0.0)[None, :]
    duv = du1[idx]
    dvv = dv1[idx]
    lu = np.zeros(n)
    lv = np.zeros(n)
    for _ in range(2):
        s1 = W.sum(axis=1) + 1e-9
        lu = (W * duv[None, :]).sum(axis=1) / s1
        lv = (W * dvv[None, :]).sum(axis=1) / s1
        rr = np.sqrt((duv[None, :] - lu[:, None]) ** 2 +
                     (dvv[None, :] - lv[:, None]) ** 2)
        W = W / (1.0 + (rr / 0.55) ** 2)
    s1 = W.sum(axis=1)
    s2 = (W * W).sum(axis=1) + 1e-12
    ne = (s1 * s1) / s2
    alpha = np.clip(ne / (ne + 3.0), 0.0, 0.95)
    alpha *= np.clip(s1 / 0.75, 0.0, 1.0)
    refu = np.clip(up + alpha * (lu - up), -12.0, 12.0)
    refv = np.clip(vp + alpha * (lv - vp), -12.0, 12.0)
    return refu, refv


def estimate(A, B, G):
    global _B_IMG
    a = _prep(A, G)
    b = _prep(B, G)
    _B_IMG = b

    # Wide-context local ZNCC grid, used both as a predictor and as a fallback.
    Ug, Vg, Qg = _grid_correlation(a, b)
    Ug = np.nan_to_num(Ug)
    Vg = np.nan_to_num(Vg)
    Qg = np.clip(np.nan_to_num(Qg), 0.0, 3.0)
    gx, gy = np.meshgrid(_CENT, _CENT)
    M_grid = _grid_basis(gx.ravel(), gy.ravel(), with_pv=True)
    r2g = (gx.ravel() - _CX) ** 2 + (gy.ravel() - _CX) ** 2
    wspg = np.exp(-r2g / (2.0 * 32.0 * 32.0)) + 1e-4
    wgrid = wspg * (Qg.ravel() + 0.006)
    reg_grid = [1e-6, 0.002, 0.002, 0.012, 0.018, 0.012]
    cu_g, cv_g, _ = _robust_fit(M_grid, Ug.ravel(), Vg.ravel(), wgrid, reg_grid, 6)
    VC = 8.25 / (_SCALE * _SCALE)
    tar_grid = np.array([1.0, 0.0, 0.0, VC, 0.0, VC], float)
    u_wide = float(tar_grid @ cu_g)
    v_wide = float(tar_grid @ cv_g)
    if not (np.isfinite(u_wide) and np.isfinite(v_wide)):
        u_wide = float(Ug[3, 3])
        v_wide = float(Vg[3, 3])

    # A cleaned nonparametric grid field for predicting particle displacement.
    predU = (_grid_basis(gx.ravel(), gy.ravel(), with_pv=False) @ cu_g).reshape(_NG, _NG)
    predV = (_grid_basis(gx.ravel(), gy.ravel(), with_pv=False) @ cv_g).reshape(_NG, _NG)
    Um = nd.median_filter(Ug, size=3, mode='nearest')
    Vm = nd.median_filter(Vg, size=3, mode='nearest')
    low = Qg < 0.0012
    outU = (~low) & (np.abs(Ug - Um) > 5.5)
    outV = (~low) & (np.abs(Vg - Vm) > 5.5)
    Uc = np.where(low, predU, Ug)
    Vc = np.where(low, predV, Vg)
    Uc = np.where(outU, Um, Uc)
    Vc = np.where(outV, Vm, Vc)
    wsm = np.where(low | outU | outV, 0.03, Qg) + 0.006
    den = nd.gaussian_filter(wsm, 0.40, mode='nearest') + 1e-9
    Us = nd.gaussian_filter(Uc * wsm, 0.40, mode='nearest') / den
    Vs = nd.gaussian_filter(Vc * wsm, 0.40, mode='nearest') / den
    ag = np.clip(Qg / (Qg + 0.004), 0.0, 1.0)
    ag = np.where(low, 0.0, ag)
    ag = np.where(outU | outV, 0.25 * ag, ag)
    Uf = np.clip(ag * Us + (1.0 - ag) * predU, -12.0, 12.0)
    Vf = np.clip(ag * Vs + (1.0 - ag) * predV, -12.0, 12.0)

    # Detect bright particles in A and localize them with a squared-weight centroid.
    siga = _noise_sigma(a)
    sigb = _noise_sigma(b)
    px, py, ha = _find_particles(a, siga, 40.0, 430)
    if px.size < 5:
        return u_wide, v_wide
    up = np.clip(_bilinear_regular(Uf, _C0, _DS, px, py), -11.0, 11.0)
    vp = np.clip(_bilinear_regular(Vf, _C0, _DS, px, py), -11.0, 11.0)
    u0 = np.round(up).astype(int)
    v0 = np.round(vp).astype(int)

    # 5x5 Gaussian-weighted templates sampled on the same fractional lattice as B.
    yyA = py[:, None] + _PDY[None, :]
    xxA = px[:, None] + _PDX[None, :]
    patchA = _sample_bilinear(a, yyA, xxA)
    tmean = patchA @ _WP
    Tc = patchA - tmean[:, None]
    varT = (Tc * Tc) @ _WP
    baseY = py[:, None] + v0[:, None] + _PDY[None, :]
    baseX = px[:, None] + u0[:, None] + _PDX[None, :]

    # Pass 1: coarse correlation surface at offsets -6,-4,...,6.
    N = px.size
    Cc = np.empty((N, 7, 7), float)
    for iy, sy in enumerate(_CSH):
        for ix, sx in enumerate(_CSH):
            Cc[:, iy, ix] = _corr_at(baseY, baseX, sy, sx, Tc, varT, _WP)
    du_c = u0[:, None, None] + _CSH[None, None, :]
    dv_c = v0[:, None, None] + _CSH[None, :, None]
    score1 = Cc - 0.008 * ((du_c - up[:, None, None]) ** 2 +
                           (dv_c - vp[:, None, None]) ** 2)
    py1, px1, cm1, uni1, inter1, sx1, sy1 = _peak_stats(Cc, score1, 2.0)
    ii = np.arange(N)
    du1 = u0 + _CSH[px1] + sx1
    dv1 = v0 + _CSH[py1] + sy1
    snr = ha / siga
    bq = np.clip((snr - 1.5) / 4.0, 0.15, 1.0)
    q1 = np.maximum(cm1, 0.0) ** 2 * (0.2 + 0.8 * uni1) * bq
    valid1 = inter1 & (cm1 > 0.18) & (np.abs(du1) < 12.0) & (np.abs(dv1) < 12.0)

    # Robust local-neighbourhood displacement field used as the second-pass prior.
    refu, refv = _local_refine(px, py, du1, dv1, q1, valid1, up, vp)

    # Pass 2: choose coarse peak with refined prior, then fine 5x5 search around it.
    score2 = Cc - 0.013 * ((du_c - refu[:, None, None]) ** 2 +
                           (dv_c - refv[:, None, None]) ** 2)
    arg2 = np.argmax(score2.reshape(N, -1), axis=1)
    cy = arg2 // 7
    cx = arg2 % 7
    sh_y = _CSH[cy]
    sh_x = _CSH[cx]

    Cf = np.empty((N, 5, 5), float)
    for iy, fdy in enumerate(_FARR):
        for ix, fdx in enumerate(_FARR):
            Cf[:, iy, ix] = _corr_at(baseY, baseX, sh_y + fdy, sh_x + fdx,
                                     Tc, varT, _WP)
    du_f = u0[:, None, None] + sh_x[:, None, None] + _FARR[None, None, :]
    dv_f = v0[:, None, None] + sh_y[:, None, None] + _FARR[None, :, None]
    score_f = Cf - 0.015 * ((du_f - refu[:, None, None]) ** 2 +
                            (dv_f - refv[:, None, None]) ** 2)
    pyf, pxf, cm2, uni2, inter2, sx2, sy2 = _peak_stats(Cf, score_f, 1.0)
    du2 = u0 + sh_x + _FARR[pxf] + sx2
    dv2 = v0 + sh_y + _FARR[pyf] + sy2
    q2 = np.maximum(cm2, 0.0) ** 2 * (0.25 + 0.75 * uni2) * bq
    valid2 = inter2 & (cm2 > 0.15) & (np.abs(du2) < 13.0) & (np.abs(dv2) < 13.0)

    # Fall back to coarse observations where the fine peak left the valid interior.
    du = du2.copy()
    dv = dv2.copy()
    qq = q2.copy()
    vv = valid2.copy()
    fb = valid1 & (~valid2)
    du[fb] = du1[fb]
    dv[fb] = dv1[fb]
    qq[fb] = 0.25 * q1[fb]
    vv[fb] = True
    if np.sum(vv) < 8:
        return u_wide, v_wide

    xm = px[vv]
    ym = py[vv]
    uu = du[vv]
    vv_obs = dv[vv]
    qv = np.maximum(qq[vv], 1e-6)

    # Adaptive bandwidth: tighter in dense/high-quality flow, wider when sparse.
    ngood = float(xm.size)
    h = float(np.clip(40.0 * np.sqrt(72.0 / max(nvalid := ngood, 20.0)), 18.0, 44.0))
    r2 = (xm - _CX) ** 2 + (ym - _CX) ** 2
    wsp = np.exp(-r2 / (2.0 * h * h)) + 1e-6
    w0 = wsp * qv

    X = (xm - _CX) / h
    Y = (ym - _CX) / h
    M = np.column_stack([
        np.ones_like(X), X, Y,
        X * X, X * Y, Y * Y
    ])
    reg_loc = [1e-5, 0.003, 0.003, 0.014, 0.020, 0.014]
    cu_p, cv_p, wfin = _robust_fit(M, uu, vv_obs, w0, reg_loc, 7)

    vr = 8.25 / (h * h)
    target = np.array([1.0, 0.0, 0.0, vr, 0.0, vr], float)
    u_part = float(target @ cu_p)
    v_part = float(target @ cv_p)

    # Reliability: blend smoothly toward the wide estimate only when evidence is weak.
    s1 = float(wfin.sum()) + 1e-12
    s2 = float((wfin * wfin).sum()) + 1e-12
    neff = (s1 * s1) / s2
    ru = M @ cu_p - uu
    rv = M @ cv_p - vv_obs
    rr = np.sqrt(ru * ru + rv * rv)
    order = np.argsort(rr)
    cw = np.cumsum(np.maximum(wfin[order], 0.0))
    if cw[-1] > 0.0:
        kmed = int(np.searchsorted(cw, 0.5 * cw[-1]))
        medrr = float(rr[order[min(kmed, rr.size - 1)]])
    else:
        medrr = 1.0
    alpha = neff / (neff + 10.0)
    alpha *= 1.0 / (1.0 + (medrr / 0.55) ** 2)
    alpha = float(np.clip(alpha, 0.0, 0.97))
    diff = float(np.hypot(u_part - u_wide, v_part - v_wide))
    if diff > 5.0:
        alpha *= 5.0 / diff

    u = u_wide + alpha * (u_part - u_wide)
    v = v_wide + alpha * (v_part - v_wide)
    if not (np.isfinite(u) and np.isfinite(v)) or abs(u) > 15.0 or abs(v) > 15.0:
        return u_wide, v_wide
    return float(u), float(v)
