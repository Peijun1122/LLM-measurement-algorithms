import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _initial(A, B):
    q = 64
    k = (A.shape[0] - q) // 2
    a0 = A[k:k + q, k:k + q]
    b0 = B[k:k + q, k:k + q]
    yy, xx = np.mgrid[:q, :q]
    c = (q - 1) / 2.0
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 9.0 ** 2))
    a = (a0 - (a0 * w).sum() / (w.sum() + 1e-12)) * w
    b = b0 - b0.mean()
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    R = 10
    cc = q // 2
    S = corr[cc - R:cc + R + 1, cc - R:cc + R + 1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    i = int(np.clip(i, 1, 2 * R - 1))
    j = int(np.clip(j, 1, 2 * R - 1))
    du = (j - R) + _p3(S[i, j - 1], S[i, j], S[i, j + 1])
    dv = (i - R) + _p3(S[i - 1, j], S[i, j], S[i + 1, j])
    return float(du), float(dv)


_Q = 88
_OFF = 20
_C0 = 63.5
_YY, _XX = np.mgrid[:_Q, :_Q].astype(float)
_CX_LOCAL = (_Q - 1) / 2.0
_PX = (_XX - _CX_LOCAL) / 10.0
_PY = (_YY - _CX_LOCAL) / 10.0
_PX2 = _PX * _PX
_PXY = _PX * _PY
_PY2 = _PY * _PY
_PR2 = (_XX - _CX_LOCAL) ** 2 + (_YY - _CX_LOCAL) ** 2
_PBASIS = np.stack(
    [np.ones_like(_PX), _PX, _PY, _PX2, _PXY, _PY2], axis=-1
).reshape(-1, 6)
_MEAN_X2_10 = ((10.0 * 10.0 - 1.0) / 12.0) / 100.0


def _intensity_fit(A, B):
    p = np.zeros(12, float)
    u0, v0 = _initial(A, B)
    p[0] = u0
    p[6] = v0

    Ac = A[_OFF:_OFF + _Q, _OFF:_OFF + _Q]
    Bc = B[_OFF:_OFF + _Q, _OFF:_OFF + _Q]

    stages = (
        (1.4, 4, 6.5, False),
        (0.80, 4, 7.5, True),
        (0.0, 4, 7.0, True),
    )

    for sigma, iters, sw, quadratic in stages:
        if sigma > 0.0:
            a = nd.gaussian_filter(Ac, sigma, mode='nearest')
            b = nd.gaussian_filter(Bc, sigma, mode='nearest')
        else:
            a = Ac
            b = Bc

        ay, ax = np.gradient(a)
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
                b, [yy, xx], order=3, mode='nearest'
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


_OFFS5 = np.arange(-2, 3, dtype=float)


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

    pts = []
    snrs = []
    for y, x in zip(ys, xs):
        patch = S[y - 2:y + 3, x - 2:x + 3]
        base = float(np.median(patch))
        w = np.maximum(patch - base, 0.0)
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
        if key in grid:
            grid[key].append(j)
        else:
            grid[key] = [j]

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

    neff = float(wcur.sum())
    return cu, cv, rad, sc, neff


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


def estimate(A, B, G):
    A0 = np.asarray(A, float) - np.asarray(G, float)
    B0 = np.asarray(B, float) - np.asarray(G, float)
    A0 -= np.median(A0)
    B0 -= np.median(B0)

    p, u_base, v_base = _intensity_fit(A0, B0)

    ptsA, snrA = _detect(A0)
    ptsB, snrB = _detect(B0)
    if len(ptsA) < 4 or len(ptsB) < 4:
        return u_base, v_base

    pu, pv = _pred_poly(p, ptsA)
    predx = ptsA[:, 0] + pu
    predy = ptsA[:, 1] + pv

    ia, ib = _match(ptsA, predx, predy, ptsB, 2.3)
    if len(ia) < 4:
        return u_base, v_base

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
        return u_base, v_base

    pAu, pAv = _pred_poly(p, PA)
    disp = PB - PA
    rr0 = np.hypot(disp[:, 0] - pAu, disp[:, 1] - pAv)

    sig_s, ne0 = _choose_sigma(PA, rr0, 1.5)
    if sig_s is None:
        return u_base, v_base

    order = 2 if (ne0 >= 11.0 and len(PA) >= 8) else 1
    if order == 2:
        M0 = _corr_basis(PA, 2)
        if np.linalg.matrix_rank(M0) < 6:
            order = 1

    fit = _fit_correction(PA, PB, p, SA, SB, sig_s, order, None)
    if fit is None:
        return u_base, v_base

    cu, cv, _, _, _ = fit

    # Second coherent pass using the corrected predictor.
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
            guide = np.hypot(
                d2[:, 0] - pA2u - c2u,
                d2[:, 1] - pA2v - c2v
            )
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
                    cu, cv = fit2[0], fit2[1]
                    order = order2
                    fit = fit2

    cu, cv, rad, sc, neff = fit

    # Mean of the correction over the central 10 x 10 pixels.
    mean_x2 = ((10.0 * 10.0 - 1.0) / 12.0) / 400.0
    if order == 2:
        cmean_u = cu[0] + (cu[3] + cu[5]) * mean_x2
        cmean_v = cv[0] + (cv[3] + cv[5]) * mean_x2
    else:
        cmean_u = cu[0]
        cmean_v = cv[0]

    alpha = float(np.clip((neff - 5.0) / 18.0, 0.0, 1.0))
    alpha *= float(np.clip((0.45 - sc) / 0.30, 0.0, 1.0))
    cmag = abs(cmean_u) + abs(cmean_v)
    if cmag > 1.2:
        alpha *= max(0.0, 1.0 - (cmag - 1.2) / 2.0)
    alpha = min(alpha, 0.95)

    return float(u_base + alpha * cmean_u), float(v_base + alpha * cmean_v)
