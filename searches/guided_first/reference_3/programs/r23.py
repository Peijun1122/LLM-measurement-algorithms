import numpy as np
from scipy import ndimage as nd

_C0 = 63.5
_Q = 88
_OFF = 20
_YY, _XX = np.mgrid[:_Q, :_Q].astype(float)
_CXL = (_Q - 1) / 2.0
_PX = (_XX - _CXL) / 10.0
_PY = (_YY - _CXL) / 10.0
_PX2 = _PX * _PX
_PXY = _PX * _PY
_PY2 = _PY * _PY
_PR2 = (_XX - _CXL) ** 2 + (_YY - _CXL) ** 2
_PBASIS = np.stack(
    [np.ones_like(_PX), _PX, _PY, _PX2, _PXY, _PY2], axis=-1
).reshape(-1, 6)
_MEAN_X2_10 = ((10.0 * 10.0 - 1.0) / 12.0) / 100.0
_Y128, _X128 = np.mgrid[:128, :128].astype(float)
_OFFS5 = np.arange(-2, 3, dtype=float)
_GK5 = np.exp(-(_OFFS5[:, None] ** 2 + _OFFS5[None, :] ** 2) / (2.0 * 1.1 ** 2))


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _corr_peaks(A, B, q, sigma, R, ntop):
    n = A.shape[0]
    k = (n - q) // 2
    a0 = A[k:k + q, k:k + q]
    b0 = B[k:k + q, k:k + q]
    yy, xx = np.mgrid[:q, :q].astype(float)
    c = (q - 1) / 2.0
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * sigma * sigma))
    a = (a0 - (a0 * w).sum() / (w.sum() + 1e-12)) * w
    b = b0 - b0.mean()
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    cc = q // 2
    S = corr[cc - R:cc + R + 1, cc - R:cc + R + 1]
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    ys, xs = np.nonzero(S >= mx)
    keep = (ys > 0) & (ys < 2 * R) & (xs > 0) & (xs < 2 * R)
    ys = ys[keep]
    xs = xs[keep]
    if ys.size == 0:
        i, j = np.unravel_index(np.argmax(S), S.shape)
        i = int(np.clip(i, 1, 2 * R - 1))
        j = int(np.clip(j, 1, 2 * R - 1))
        du = (j - R) + _p3(S[i, j - 1], S[i, j], S[i, j + 1])
        dv = (i - R) + _p3(S[i - 1, j], S[i, j], S[i + 1, j])
        return [(float(du), float(dv))]

    vals = S[ys, xs]
    order = np.argsort(-vals)
    out = []
    for t in order:
        y = int(ys[t])
        x = int(xs[t])
        du = (x - R) + _p3(S[y, x - 1], S[y, x], S[y, x + 1])
        dv = (y - R) + _p3(S[y - 1, x], S[y, x], S[y + 1, x])
        ok = True
        for pu, pv in out:
            if (du - pu) ** 2 + (dv - pv) ** 2 < 4.0:
                ok = False
                break
        if ok:
            out.append((float(du), float(dv)))
        if len(out) >= ntop:
            break
    if not out:
        out = [(0.0, 0.0)]
    return out


def _corr_candidates(A, B):
    raw = []
    raw += _corr_peaks(A, B, 64, 9.0, 10, 2)
    raw += _corr_peaks(A, B, 48, 8.0, 9, 2)
    raw += _corr_peaks(A, B, 80, 11.0, 10, 1)
    out = []
    for u, v in raw:
        ok = True
        for pu, pv in out:
            if (u - pu) ** 2 + (v - pv) ** 2 < 1.2:
                ok = False
                break
        if ok:
            out.append((u, v))
    if not out:
        out = [(0.0, 0.0)]
    return out


def _prepare_check(A, B):
    As = nd.gaussian_filter(A, 0.55, mode='nearest')
    Bs = nd.gaussian_filter(B, 0.55, mode='nearest')
    Bsp = nd.spline_filter(Bs, order=3, mode='nearest')
    y0 = 32
    q = 64
    Ac = As[y0:y0 + q, y0:y0 + q].copy()
    yy, xx = np.mgrid[y0:y0 + q, y0:y0 + q].astype(float)
    med = float(np.median(As))
    below = As[As < med]
    if below.size > 40:
        sig = float(np.median(med - below) / 0.67448975)
    else:
        sig = float(np.std(As))
    sig = max(sig, 1e-6)
    scale = max(2.0 * sig, 1e-6)
    w = np.exp(-((xx - _C0) ** 2 + (yy - _C0) ** 2) / (2.0 * 8.5 ** 2))
    return {
        'Bsp': Bsp, 'Ac': Ac, 'YY': yy, 'XX': xx,
        'w': w, 'wsum': float(w.sum()) + 1e-12,
        'scale': scale,
    }


def _cost_field(env, U, V):
    yy = env['YY'] + V
    xx = env['XX'] + U
    bw = nd.map_coordinates(
        env['Bsp'], [yy, xx], order=3, mode='nearest', prefilter=False
    )
    r = bw - env['Ac']
    z = r / env['scale']
    val = np.log1p(z * z)
    return float((env['w'] * val).sum() / env['wsum'])


def _search_alpha(env, Ub, Vb, Uc, Vc, base_cost, maxa):
    if Uc is None or maxa <= 1e-4:
        return 0.0, base_cost
    n = 9
    alphas = np.linspace(0.0, float(maxa), n)
    costs = np.full(n, 1e30, float)
    costs[0] = base_cost
    for k in range(1, n):
        a = float(alphas[k])
        costs[k] = _cost_field(env, Ub + a * Uc, Vb + a * Vc)
    k = int(np.argmin(costs))
    best_a = float(alphas[k])
    best_c = float(costs[k])
    if 0 < k < n - 1:
        a0 = costs[k - 1]
        b0 = costs[k]
        c0 = costs[k + 1]
        den = a0 - 2.0 * b0 + c0
        if den > 1e-12:
            da = 0.5 * (a0 - c0) / den
            step = float(alphas[1] - alphas[0])
            ar = float(np.clip(best_a + da * step,
                               alphas[k - 1], alphas[k + 1]))
            cr = _cost_field(env, Ub + ar * Uc, Vb + ar * Vc)
            if cr < best_c:
                best_a = ar
                best_c = cr
    return best_a, best_c


def _intensity_fit(A, B, u0, v0):
    p = np.zeros(12, float)
    p[0] = u0
    p[6] = v0

    Ac = A[_OFF:_OFF + _Q, _OFF:_OFF + _Q]
    Bc = B[_OFF:_OFF + _Q, _OFF:_OFF + _Q]

    stages = (
        (1.40, 4, 6.5, False),
        (0.80, 4, 7.5, True),
        (0.00, 4, 7.0, True),
    )

    for sigma, iters, sw, quadratic in stages:
        if sigma > 0.0:
            a = nd.gaussian_filter(Ac, sigma, mode='nearest')
            b = nd.gaussian_filter(Bc, sigma, mode='nearest')
        else:
            a = Ac
            b = Bc

        ay, ax = np.gradient(a)
        bsp = nd.spline_filter(b, order=3, mode='nearest')
        w0 = np.exp(-_PR2 / (2.0 * sw * sw))
        if quadratic:
            active = list(range(12))
        else:
            active = [0, 1, 2, 6, 7, 8]
        k0 = active.index(0)
        k6 = active.index(6)

        for _ in range(iters):
            U = (p[0] + p[1] * _PX + p[2] * _PY +
                 p[3] * _PX2 + p[4] * _PXY + p[5] * _PY2)
            V = (p[6] + p[7] * _PX + p[8] * _PY +
                 p[9] * _PX2 + p[10] * _PXY + p[11] * _PY2)
            yy = _YY + V
            xx = _XX + U
            bw = nd.map_coordinates(
                bsp, [yy, xx], order=3, mode='nearest', prefilter=False
            )
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a

            inside = ((yy >= 0.0) & (yy <= _Q - 1.0) &
                      (xx >= 0.0) & (xx <= _Q - 1.0))
            wi = w0 * inside
            den = float(wi.sum()) + 1e-12
            sc = float(np.sqrt((wi * r * r).sum() / den)) + 1e-9
            w = wi / (1.0 + (r / (2.0 * sc)) ** 2)

            gxf = gx.ravel()
            gyf = gy.ravel()
            rf = r.ravel()
            wf = w.ravel()
            cols = []
            for idx in active:
                if idx < 6:
                    cols.append(gxf * _PBASIS[:, idx])
                else:
                    cols.append(gyf * _PBASIS[:, idx - 6])
            J = np.stack(cols, axis=1)
            H = J.T @ (J * wf[:, None])
            rhs = J.T @ (wf * rf)
            tr = float(np.trace(H)) + 1e-12
            H += np.eye(H.shape[0]) * (2e-4 * tr + 1e-12)
            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]

            for k, idx in enumerate(active):
                val = float(dp[k])
                if idx in (0, 6):
                    val = float(np.clip(val, -1.0, 1.0))
                else:
                    val = float(np.clip(val, -0.5, 0.5))
                p[idx] += val
            if abs(dp[k0]) + abs(dp[k6]) < 1.5e-3:
                break

    uc = p[0] + (p[3] + p[5]) * _MEAN_X2_10
    vc = p[6] + (p[9] + p[11]) * _MEAN_X2_10
    return p, float(uc), float(vc)


def _pred_poly(p, pts):
    x = (pts[:, 0] - _C0) / 10.0
    y = (pts[:, 1] - _C0) / 10.0
    u = (p[0] + p[1] * x + p[2] * y +
         p[3] * x * x + p[4] * x * y + p[5] * y * y)
    v = (p[6] + p[7] * x + p[8] * y +
         p[9] * x * x + p[10] * x * y + p[11] * y * y)
    return u, v


def _base_field(p, X, Y):
    x = (X - _C0) / 10.0
    y = (Y - _C0) / 10.0
    u = (p[0] + p[1] * x + p[2] * y +
         p[3] * x * x + p[4] * x * y + p[5] * y * y)
    v = (p[6] + p[7] * x + p[8] * y +
         p[9] * x * x + p[10] * x * y + p[11] * y * y)
    return u, v


def _detect(I):
    S = nd.gaussian_filter(I, 0.75, mode='nearest')
    med = float(np.median(S))
    below = S[S < med]
    if below.size > 20:
        sig = float(np.median(med - below) / 0.67448975)
    else:
        sig = float(np.std(S))
    sig = max(sig, 1e-6)
    thr = med + 2.7 * sig

    mx = nd.maximum_filter(S, size=3, mode='nearest')
    mask = (S > thr) & (S >= mx)
    mask[:3, :] = False
    mask[-3:, :] = False
    mask[:, :3] = False
    mask[:, -3:] = False
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros((0, 2), float), np.zeros(0, float)

    n = S.shape[0]
    pts = []
    snrs = []
    for y, x in zip(ys, xs):
        if y < 3 or y > n - 4 or x < 3 or x > n - 4:
            continue
        patch = S[y - 2:y + 3, x - 2:x + 3]
        outer = S[y - 3:y + 4, x - 3:x + 4].ravel()
        bg = float(np.median(outer))
        w = np.maximum(patch - bg, 0.0) * _GK5
        sw = float(w.sum())
        if sw <= 1e-9:
            continue
        dx = float((w.sum(axis=0) * _OFFS5).sum() / sw)
        dy = float((w.sum(axis=1) * _OFFS5).sum() / sw)
        if abs(dx) > 1.6 or abs(dy) > 1.6:
            continue
        pts.append((float(x) + dx, float(y) + dy))
        snrs.append(max(float((S[y, x] - med) / sig), 1.0))

    if not pts:
        return np.zeros((0, 2), float), np.zeros(0, float)
    return np.asarray(pts, float), np.asarray(snrs, float)


def _detect_patch_anchors(I):
    S = nd.gaussian_filter(I, 0.80, mode='nearest')
    D = S - nd.gaussian_filter(I, 2.60, mode='nearest')
    med = float(np.median(D))
    below = D[D < med]
    if below.size > 40:
        sig = float(np.median(med - below) / 0.67448975)
    else:
        sig = float(np.std(D))
    sig = max(sig, 1e-7)

    mx = nd.maximum_filter(D, size=3, mode='nearest')
    mask = (D > med + 2.6 * sig) & (D >= mx)
    mask[:9, :] = False
    mask[-9:, :] = False
    mask[:, :9] = False
    mask[:, -9:] = False

    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, float)

    r2 = (xs - _C0) ** 2 + (ys - _C0) ** 2
    keep = r2 < 42.0 ** 2
    ys = ys[keep]
    xs = xs[keep]
    r2 = r2[keep]
    if ys.size == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, float)

    snr = np.maximum((D[ys, xs] - med) / sig, 1.0)
    score = snr / (1.0 + r2 / 1400.0)
    order = np.argsort(-score)
    if order.size > 110:
        order = order[:110]
    return ys[order], xs[order], snr[order]


def _match(ptsA, predx, predy, ptsB, radius):
    na = len(ptsA)
    nb = len(ptsB)
    if na == 0 or nb == 0:
        return np.zeros(0, int), np.zeros(0, int)

    bs = 2.0
    grid = {}
    for j in range(nb):
        bx, by = ptsB[j]
        key = (int(np.floor(bx / bs)), int(np.floor(by / bs)))
        grid.setdefault(key, []).append(j)

    R2 = radius * radius
    best_b = np.full(na, -1, int)
    best_d = np.full(na, 1e30, float)

    for i in range(na):
        px = float(predx[i])
        py = float(predy[i])
        gx = int(np.floor(px / bs))
        gy = int(np.floor(py / bs))
        dmin = 1e30
        bmin = -1
        for iy in range(gy - 2, gy + 3):
            for ix in range(gx - 2, gx + 3):
                lst = grid.get((ix, iy))
                if lst is None:
                    continue
                for j in lst:
                    dx = float(ptsB[j, 0]) - px
                    dy = float(ptsB[j, 1]) - py
                    d2 = dx * dx + dy * dy
                    if d2 < dmin:
                        dmin = d2
                        bmin = j
        if bmin >= 0 and dmin < R2:
            best_b[i] = bmin
            best_d[i] = dmin

    best_a_for_b = np.full(nb, -1, int)
    best_d_for_b = np.full(nb, 1e30, float)
    for i in range(na):
        b = best_b[i]
        if b >= 0 and best_d[i] < best_d_for_b[b]:
            best_d_for_b[b] = best_d[i]
            best_a_for_b[b] = i

    ia = []
    ib = []
    for i in range(na):
        b = best_b[i]
        if b >= 0 and best_a_for_b[b] == i:
            ia.append(i)
            ib.append(b)
    return np.asarray(ia, int), np.asarray(ib, int)


def _corr_basis(ptsA, order):
    x = (ptsA[:, 0] - _C0) / 20.0
    y = (ptsA[:, 1] - _C0) / 20.0
    if order == 2:
        return np.column_stack(
            [np.ones(len(ptsA)), x, y, x * x, x * y, y * y]
        )
    return np.column_stack([np.ones(len(ptsA)), x, y])


def _eval_corr(cu, cv, order, ptsA):
    M = _corr_basis(ptsA, order)
    return M @ cu, M @ cv


def _eval_corr_grid(cu, cv, order, X, Y):
    x = (X - _C0) / 20.0
    y = (Y - _C0) / 20.0
    if order == 2:
        M = np.stack(
            [np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1
        )
    else:
        M = np.stack([np.ones_like(x), x, y], axis=-1)
    return M @ cu, M @ cv


def _fit_correction(ptsA, ptsB, p, snrA, snrB,
                    sigma_s, order, guide=None):
    n = len(ptsA)
    if n < 3:
        return None

    disp = ptsB - ptsA
    pu, pv = _pred_poly(p, ptsA)
    yu = disp[:, 0] - pu
    yv = disp[:, 1] - pv

    dx = ptsA[:, 0] - _C0
    dy = ptsA[:, 1] - _C0
    r2 = dx * dx + dy * dy
    wspace = np.exp(-r2 / (2.0 * sigma_s * sigma_s))

    q = np.clip(np.minimum(snrA, snrB) / 5.0, 0.25, 2.5)
    q = q * q
    base = wspace * q
    if float(base.sum()) < 0.5:
        return None

    M = _corr_basis(ptsA, order)
    ncol = M.shape[1]
    if n < ncol or np.linalg.matrix_rank(M) < ncol:
        return None

    if guide is None:
        rr = np.hypot(yu, yv)
    else:
        rr = np.asarray(guide, float)
    sc0 = max(1.4826 * float(np.median(rr)), 0.035)
    wcur = base / (1.0 + (rr / (2.5 * sc0)) ** 2)
    near = wspace > 0.15
    if int(near.sum()) < 4:
        near = np.ones(n, bool)

    cu = None
    cv = None
    rad = rr
    sc = sc0
    for _ in range(4):
        sw = np.sqrt(np.maximum(wcur, 1e-12))
        Mw = M * sw[:, None]
        try:
            cu = np.linalg.lstsq(Mw, yu * sw, rcond=None)[0]
            cv = np.linalg.lstsq(Mw, yv * sw, rcond=None)[0]
        except np.linalg.LinAlgError:
            return None
        ru = yu - M @ cu
        rv = yv - M @ cv
        rad = np.hypot(ru, rv)
        vals = rad[near] if int(near.sum()) >= 4 else rad
        sc = max(1.4826 * float(np.median(vals)), 0.028)
        wcur = base / (1.0 + (rad / (2.0 * sc)) ** 2)

    return cu, cv, rad, sc, float(wcur.sum()), wcur


def _choose_sigma(ptsA, rr, rthr):
    dx = ptsA[:, 0] - _C0
    dy = ptsA[:, 1] - _C0
    r2 = dx * dx + dy * dy
    mask = (r2 < 2500.0) & (rr < rthr)
    if int(mask.sum()) < 3:
        mask = (r2 < 2500.0)
    if int(mask.sum()) < 3:
        return None, 0.0
    r2m = r2[mask]
    best_s = 24.0
    best_n = 0.0
    for s in (6.0, 7.0, 8.0, 9.0, 10.0, 12.0,
              14.0, 16.0, 18.0, 21.0, 24.0):
        ne = float(np.exp(-r2m / (2.0 * s * s)).sum())
        best_s = s
        best_n = ne
        if ne >= 18.0:
            break
    return best_s, best_n


def _point_correction(p, ptsA, snrA, ptsB, snrB):
    if len(ptsA) < 4 or len(ptsB) < 4:
        return None

    pu, pv = _pred_poly(p, ptsA)
    predx = ptsA[:, 0] + pu
    predy = ptsA[:, 1] + pv
    ia, ib = _match(ptsA, predx, predy, ptsB, 2.3)
    if len(ia) < 4:
        return None

    PA = ptsA[ia]
    PB = ptsB[ib]
    SA = snrA[ia]
    SB = snrB[ib]
    r2c = (PA[:, 0] - _C0) ** 2 + (PA[:, 1] - _C0) ** 2
    near_lim = r2c < 2500.0
    PA = PA[near_lim]
    PB = PB[near_lim]
    SA = SA[near_lim]
    SB = SB[near_lim]
    if len(PA) < 4:
        return None

    pAu, pAv = _pred_poly(p, PA)
    disp = PB - PA
    rr0 = np.hypot(disp[:, 0] - pAu, disp[:, 1] - pAv)
    sig_s, ne0 = _choose_sigma(PA, rr0, 1.5)
    if sig_s is None:
        return None

    order = 2 if (ne0 >= 11.0 and len(PA) >= 8) else 1
    if order == 2:
        M0 = _corr_basis(PA, 2)
        if np.linalg.matrix_rank(M0) < 6:
            order = 1

    fit = _fit_correction(PA, PB, p, SA, SB, sig_s, order, None)
    if fit is None:
        return None
    cu, cv, rad, sc, neff, wcur = fit
    PAc, PBc, SAc, SBc = PA, PB, SA, SB

    cu_all, cv_all = _eval_corr(cu, cv, order, ptsA)
    predx2 = ptsA[:, 0] + pu + cu_all
    predy2 = ptsA[:, 1] + pv + cv_all
    ia2, ib2 = _match(ptsA, predx2, predy2, ptsB, 1.6)
    if len(ia2) >= 4:
        PA2 = ptsA[ia2]
        PB2 = ptsB[ib2]
        SA2 = snrA[ia2]
        SB2 = snrB[ib2]
        r2c2 = (PA2[:, 0] - _C0) ** 2 + (PA2[:, 1] - _C0) ** 2
        m2 = r2c2 < 2500.0
        PA2 = PA2[m2]
        PB2 = PB2[m2]
        SA2 = SA2[m2]
        SB2 = SB2[m2]
        if len(PA2) >= 4:
            pA2u, pA2v = _pred_poly(p, PA2)
            d2 = PB2 - PA2
            c2u, c2v = _eval_corr(cu, cv, order, PA2)
            guide = np.hypot(d2[:, 0] - pA2u - c2u,
                             d2[:, 1] - pA2v - c2v)
            sig2, ne2 = _choose_sigma(PA2, guide, 1.0)
            if sig2 is not None:
                order2 = 2 if (ne2 >= 11.0 and len(PA2) >= 8) else 1
                if order2 == 2:
                    M2 = _corr_basis(PA2, 2)
                    if np.linalg.matrix_rank(M2) < 6:
                        order2 = 1
                fit2 = _fit_correction(
                    PA2, PB2, p, SA2, SB2, sig2, order2, guide
                )
                if fit2 is not None:
                    cu, cv, rad, sc, neff, wcur = fit2
                    order = order2
                    fit = fit2
                    PAc, PBc, SAc, SBc = PA2, PB2, SA2, SB2

    mean_x2 = ((10.0 * 10.0 - 1.0) / 12.0) / 400.0
    if order == 2:
        cmu = float(cu[0] + (cu[3] + cu[5]) * mean_x2)
        cmv = float(cv[0] + (cv[3] + cv[5]) * mean_x2)
    else:
        cmu = float(cu[0])
        cmv = float(cv[0])

    maxa = float(np.clip((neff - 4.0) / 14.0, 0.0, 1.0))
    maxa *= float(np.clip((0.50 - sc) / 0.28, 0.0, 1.0))
    magc = float(np.hypot(cmu, cmv))
    if magc > 2.2:
        maxa *= 2.2 / magc
    maxa = float(np.clip(maxa, 0.0, 0.95))

    pAf, pAv = _pred_poly(p, PAc)
    dispf = PBc - PAc
    yu = dispf[:, 0] - pAf
    yv = dispf[:, 1] - pAv
    qq = np.clip(np.minimum(SAc, SBc) / 5.0, 0.25, 2.5) ** 2
    wp = qq / (1.0 + (rad / (2.0 * max(sc, 0.02))) ** 2)

    return {
        'cu': cu, 'cv': cv, 'order': int(order),
        'cmu': cmu, 'cmv': cmv, 'maxa': maxa,
        'sc': float(sc), 'neff': float(neff),
        'sx': PAc[:, 0], 'sy': PAc[:, 1],
        'su': yu, 'sv': yv, 'sw': wp,
    }


def _wls(M, Y, w, ridge=3e-4):
    sw = np.sqrt(np.maximum(w, 1e-14))
    Mw = M * sw[:, None]
    Yw = Y * sw[:, None]
    H = Mw.T @ Mw
    tr = float(np.trace(H)) + 1e-12
    H += np.eye(H.shape[0]) * (ridge * tr + 1e-12)
    rhs = Mw.T @ Yw
    try:
        return np.linalg.solve(H, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(Mw, Yw, rcond=None)[0]


def _local_patch_fit(px, py, qx, qy, wq):
    rx = px - _C0
    ry = py - _C0
    r2 = rx * rx + ry * ry
    hs = (5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0,
          16.0, 19.0, 22.0, 26.0, 30.0, 34.0)
    w0 = None
    sw = 0.0
    h = hs[-1]
    for hh in hs:
        ww = wq * np.exp(-r2 / (2.0 * hh * hh))
        s = float(ww.sum())
        h = hh
        w0 = ww
        sw = s
        if s >= 10.0:
            break
    if w0 is None or sw < 1.0:
        return None

    x = rx / h
    y = ry / h
    nloc = int(np.sum(w0 > 0.05))
    if nloc >= 8 and sw >= 13.0:
        order = 2
        M = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)
    elif nloc >= 4 and sw >= 4.0:
        order = 1
        M = np.stack([np.ones_like(x), x, y], axis=1)
    else:
        order = 0
        M = np.ones((len(x), 1), float)

    Y = np.column_stack([qx, qy])
    w = w0.copy()
    coef = None
    for _ in range(4):
        coef = _wls(M, Y, w, ridge=3e-4)
        R = Y - M @ coef
        rad = np.sqrt(R[:, 0] ** 2 + R[:, 1] ** 2)
        sel = w0 > 1e-7
        if int(sel.sum()) >= 2:
            sc = 1.4826 * float(np.median(rad[sel]))
        else:
            sc = float(np.median(rad))
        sc = max(sc, 0.08)
        w = w0 / (1.0 + (rad / (4.0 * sc)) ** 2)

    if coef is None or not np.isfinite(coef).all():
        return None
    R = Y - M @ coef
    rad = np.sqrt(R[:, 0] ** 2 + R[:, 1] ** 2)
    swf = float(w.sum()) + 1e-12
    scatter = float(np.sqrt((w * rad * rad).sum() / swf))
    if order == 2:
        factor = 8.25 / (h * h)
        cu = float(coef[0, 0] + (coef[3, 0] + coef[5, 0]) * factor)
        cv = float(coef[0, 1] + (coef[3, 1] + coef[5, 1]) * factor)
    else:
        cu = float(coef[0, 0])
        cv = float(coef[0, 1])
    return coef, int(order), float(h), cu, cv, swf, scatter


def _eval_patch_grid(coef, order, h, X, Y):
    x = (X - _C0) / h
    y = (Y - _C0) / h
    if order == 2:
        M = np.stack(
            [np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1
        )
    elif order == 1:
        M = np.stack([np.ones_like(x), x, y], axis=-1)
    else:
        M = np.ones(x.shape + (1,), float)
    return M @ coef[:, 0], M @ coef[:, 1]


def _patch_correction(A, B, p, ys, xs, snr_anchor):
    if len(ys) < 4:
        return None

    if len(ys) < 12:
        hpatch = 4
        R = 5
    else:
        hpatch = 3
        R = 4

    oy, ox = np.mgrid[-hpatch:hpatch + 1, -hpatch:hpatch + 1]
    oy = oy.ravel()
    ox = ox.ravel()
    L = oy.size

    As = nd.gaussian_filter(A, 0.55, mode='nearest')
    Bs = nd.gaussian_filter(B, 0.55, mode='nearest')
    xd = (_X128 - _C0) / 10.0
    yd = (_Y128 - _C0) / 10.0
    Ub = (p[0] + p[1] * xd + p[2] * yd +
          p[3] * xd * xd + p[4] * xd * yd + p[5] * yd * yd)
    Vb = (p[6] + p[7] * xd + p[8] * yd +
          p[9] * xd * xd + p[10] * xd * yd + p[11] * yd * yd)
    Bw = nd.map_coordinates(
        Bs, [_Y128 + Vb, _X128 + Ub], order=3, mode='nearest'
    )

    Ap = As[ys[:, None] + oy[None, :], xs[:, None] + ox[None, :]]
    Ac = Ap - Ap.mean(axis=1, keepdims=True)
    normA = np.sqrt((Ac * Ac).sum(axis=1))
    valid = normA > 1e-6
    if int(valid.sum()) < 4:
        return None
    ys = ys[valid]
    xs = xs[valid]
    snr_anchor = snr_anchor[valid]
    Ac = Ac[valid]
    normA = normA[valid]
    N = len(ys)

    bestc = np.full(N, -2.0, float)
    bestdy = np.zeros(N, int)
    bestdx = np.zeros(N, int)
    for dy in range(-R, R + 1):
        yy = ys[:, None] + dy + oy[None, :]
        for dx in range(-R, R + 1):
            xx = xs[:, None] + dx + ox[None, :]
            Bp = Bw[yy, xx]
            Bc = Bp - Bp.mean(axis=1, keepdims=True)
            normB = np.sqrt((Bc * Bc).sum(axis=1)) + 1e-12
            cc = (Ac * Bc).sum(axis=1) / (normA * normB + 1e-12)
            upd = cc > bestc
            if np.any(upd):
                bestc[upd] = cc[upd]
                bestdy[upd] = dy
                bestdx[upd] = dx

    good0 = ((bestc > 0.28) &
             (np.abs(bestdy) < R) & (np.abs(bestdx) < R))
    if int(good0.sum()) < 4:
        return None
    ys = ys[good0]
    xs = xs[good0]
    snr_anchor = snr_anchor[good0]
    Ac = Ac[good0]
    normA = normA[good0]
    qy = bestdy[good0].astype(float)
    qx = bestdx[good0].astype(float)
    N = len(ys)

    Bw_s = nd.spline_filter(Bw, order=3, mode='nearest')
    gyB, gxB = np.gradient(Bw)
    gx_s = nd.spline_filter(gxB, order=3, mode='nearest')
    gy_s = nd.spline_filter(gyB, order=3, mode='nearest')

    base_y = (ys[:, None] + oy[None, :]).astype(float)
    base_x = (xs[:, None] + ox[None, :]).astype(float)
    rmsA = np.sqrt((Ac * Ac).sum(axis=1) / L) + 1e-9

    for _ in range(3):
        yy = (base_y + qy[:, None]).ravel()
        xx = (base_x + qx[:, None]).ravel()
        Bsm = nd.map_coordinates(
            Bw_s, [yy, xx], order=3, mode='nearest', prefilter=False
        ).reshape(N, L)
        Bc = Bsm - Bsm.mean(axis=1, keepdims=True)
        gx = nd.map_coordinates(
            gx_s, [yy, xx], order=3, mode='nearest', prefilter=False
        ).reshape(N, L)
        gy = nd.map_coordinates(
            gy_s, [yy, xx], order=3, mode='nearest', prefilter=False
        ).reshape(N, L)
        gx -= gx.mean(axis=1, keepdims=True)
        gy -= gy.mean(axis=1, keepdims=True)
        gain = (Bc * Ac).sum(axis=1) / ((Bc * Bc).sum(axis=1) + 1e-9)
        gain = np.clip(gain, 0.05, 8.0)
        r = Bc * gain[:, None] - Ac
        scale = np.maximum(0.65 * rmsA, 1e-6)
        wr = 1.0 / (1.0 + (r / scale[:, None]) ** 2)
        gx = gx * gain[:, None]
        gy = gy * gain[:, None]
        hxx = (wr * gx * gx).sum(axis=1)
        hxy = (wr * gx * gy).sum(axis=1)
        hyy = (wr * gy * gy).sum(axis=1)
        rx = (wr * gx * r).sum(axis=1)
        ry = (wr * gy * r).sum(axis=1)
        eps = 1e-3 * (hxx + hyy) + 1e-9
        hxx += eps
        hyy += eps
        det = hxx * hyy - hxy * hxy
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        dqx = -(hyy * rx - hxy * ry) / det
        dqy = -(hxx * ry - hxy * rx) / det
        dqx = np.clip(dqx, -0.6, 0.6)
        dqy = np.clip(dqy, -0.6, 0.6)
        qx = np.clip(qx + dqx, bestdx[good0] - 1.5, bestdx[good0] + 1.5)
        qy = np.clip(qy + dqy, bestdy[good0] - 1.5, bestdy[good0] + 1.5)

    yy = (base_y + qy[:, None]).ravel()
    xx = (base_x + qx[:, None]).ravel()
    Bsm = nd.map_coordinates(
        Bw_s, [yy, xx], order=3, mode='nearest', prefilter=False
    ).reshape(N, L)
    Bc = Bsm - Bsm.mean(axis=1, keepdims=True)
    normB = np.sqrt((Bc * Bc).sum(axis=1)) + 1e-12
    corr = (Ac * Bc).sum(axis=1) / (normA * normB + 1e-12)
    good = corr > 0.30
    if int(good.sum()) < 4:
        return None

    px = xs[good].astype(float)
    py = ys[good].astype(float)
    qx = qx[good]
    qy = qy[good]
    corr = np.clip(corr[good], 0.0, 1.0)
    snr = snr_anchor[good]
    corr_med = float(np.median(corr))
    wq = np.maximum(corr - 0.16, 0.0) ** 2
    wq *= np.clip(snr / 3.0, 0.25, 1.0)
    if float(wq.sum()) < 0.5:
        return None

    fit = _local_patch_fit(px, py, qx, qy, wq)
    if fit is None:
        return None
    coef, order, h, cu, cv, neff, scatter = fit

    maxa = float(np.clip((neff - 4.0) / 8.0, 0.0, 1.0))
    maxa *= float(np.clip((0.66 - scatter) / 0.36, 0.0, 1.0))
    maxa *= float(np.clip((corr_med - 0.28) / 0.30, 0.0, 1.0))
    magc = float(np.hypot(cu, cv))
    if magc > 2.2:
        maxa *= 2.2 / magc
    maxa = float(np.clip(maxa, 0.0, 0.90))
    return {
        'coef': coef, 'order': int(order), 'h': float(h),
        'cmu': float(cu), 'cmv': float(cv), 'maxa': maxa,
        'scatter': float(scatter), 'neff': float(neff),
        'corr_med': corr_med, 'n': int(len(px)),
        'sx': px, 'sy': py, 'su': qx, 'sv': qy, 'sw': wq,
    }


def _norm_weights(w):
    w = np.asarray(w, float)
    s = float(w.sum())
    n = len(w)
    if s <= 1e-12 or n == 0:
        return None
    return w * (float(n) / s)


def _pooled_correction(pc, qc):
    xs = []
    ys = []
    us = []
    vs = []
    ws = []
    if pc is not None:
        w = _norm_weights(pc['sw'])
        if w is not None:
            xs.append(np.asarray(pc['sx'], float))
            ys.append(np.asarray(pc['sy'], float))
            us.append(np.asarray(pc['su'], float))
            vs.append(np.asarray(pc['sv'], float))
            ws.append(w)
    if qc is not None:
        w = _norm_weights(qc['sw'])
        if w is not None:
            xs.append(np.asarray(qc['sx'], float))
            ys.append(np.asarray(qc['sy'], float))
            us.append(np.asarray(qc['su'], float))
            vs.append(np.asarray(qc['sv'], float))
            ws.append(w)
    if not xs:
        return None
    px = np.concatenate(xs)
    py = np.concatenate(ys)
    qx = np.concatenate(us)
    qy = np.concatenate(vs)
    wq = np.concatenate(ws)
    if len(px) < 6:
        return None

    fit = _local_patch_fit(px, py, qx, qy, wq)
    if fit is None:
        return None
    coef, order, h, cu, cv, neff, scatter = fit
    if order < 1 or neff < 5.5:
        return None

    maxa = float(np.clip((neff - 5.0) / 10.0, 0.0, 1.0))
    maxa *= float(np.clip((0.60 - scatter) / 0.32, 0.0, 1.0))
    magc = float(np.hypot(cu, cv))
    if magc > 2.2:
        maxa *= 2.2 / magc
    maxa = float(np.clip(maxa, 0.0, 0.92))
    if maxa <= 1e-3:
        return None
    return {
        'coef': coef, 'order': int(order), 'h': float(h),
        'cmu': float(cu), 'cmv': float(cv), 'maxa': maxa,
    }


def estimate(A, B, G):
    A0 = np.asarray(A, float) - np.asarray(G, float)
    B0 = np.asarray(B, float) - np.asarray(G, float)
    A0 -= float(np.median(A0))
    B0 -= float(np.median(B0))

    env = _prepare_check(A0, B0)
    cands = _corr_candidates(A0, B0)

    best_uv = cands[0]
    best_c = 1e30
    for u0, v0 in cands:
        U = np.full(env['YY'].shape, float(u0))
        V = np.full(env['YY'].shape, float(v0))
        c = _cost_field(env, U, V)
        if c < best_c:
            best_c = c
            best_uv = (u0, v0)

    p, u_base, v_base = _intensity_fit(A0, B0, best_uv[0], best_uv[1])

    Ub, Vb = _base_field(p, env['XX'], env['YY'])
    cbase = _cost_field(env, Ub, Vb)

    ptsA, snrA = _detect(A0)
    ptsB, snrB = _detect(B0)

    pc = _point_correction(p, ptsA, snrA, ptsB, snrB)
    ays, axs, asnr = _detect_patch_anchors(A0)
    qc = _patch_correction(A0, B0, p, ays, axs, asnr)
    pool = _pooled_correction(pc, qc)

    fields = []
    if pc is not None and pc['maxa'] > 1e-3:
        Up, Vp = _eval_corr_grid(
            pc['cu'], pc['cv'], pc['order'], env['XX'], env['YY']
        )
        if np.isfinite(Up).all() and np.isfinite(Vp).all():
            fields.append({
                'U': Up, 'V': Vp, 'maxa': float(pc['maxa']),
                'cmu': float(pc['cmu']), 'cmv': float(pc['cmv']),
            })
    if qc is not None and qc['maxa'] > 1e-3:
        Uq, Vq = _eval_patch_grid(
            qc['coef'], qc['order'], qc['h'], env['XX'], env['YY']
        )
        if np.isfinite(Uq).all() and np.isfinite(Vq).all():
            fields.append({
                'U': Uq, 'V': Vq, 'maxa': float(qc['maxa']),
                'cmu': float(qc['cmu']), 'cmv': float(qc['cmv']),
            })
    if pool is not None and pool['maxa'] > 1e-3:
        Ul, Vl = _eval_patch_grid(
            pool['coef'], pool['order'], pool['h'], env['XX'], env['YY']
        )
        if np.isfinite(Ul).all() and np.isfinite(Vl).all():
            fields.append({
                'U': Ul, 'V': Vl, 'maxa': float(pool['maxa']),
                'cmu': float(pool['cmu']), 'cmv': float(pool['cmv']),
            })

    curU = Ub.copy()
    curV = Vb.copy()
    cur_cost = cbase
    used = set()
    coefs = np.zeros(len(fields), float)
    tol = 1.0e-4

    for _ in range(min(3, len(fields))):
        best_i = -1
        best_a = 0.0
        best_cst = cur_cost
        for i, f in enumerate(fields):
            if i in used:
                continue
            at, ct = _search_alpha(
                env, curU, curV, f['U'], f['V'], cur_cost, f['maxa']
            )
            if ct < best_cst - tol:
                best_cst = ct
                best_a = at
                best_i = i
        if best_i < 0 or best_a <= 0.0:
            break
        f = fields[best_i]
        curU = curU + best_a * f['U']
        curV = curV + best_a * f['V']
        coefs[best_i] = best_a
        used.add(best_i)
        cur_cost = best_cst

    fu = 0.0
    fv = 0.0
    for i, f in enumerate(fields):
        if coefs[i] > 0.0:
            fu += coefs[i] * f['cmu']
            fv += coefs[i] * f['cmv']

    mag = float(np.hypot(fu, fv))
    if mag > 2.2:
        fac = 2.2 / mag
        fu *= fac
        fv *= fac

    return float(u_base + fu), float(v_base + fv)
