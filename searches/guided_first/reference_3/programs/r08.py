import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _initial_shift(A, B):
    q = 64
    k = (A.shape[0] - q) // 2
    a0 = A[k:k + q, k:k + q]
    b0 = B[k:k + q, k:k + q]
    yy, xx = np.mgrid[:q, :q].astype(float)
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
_CXL = (_Q - 1) / 2.0
_PX = (_XX - _CXL) / 10.0
_PY = (_YY - _CXL) / 10.0
_PR2 = (_XX - _CXL) ** 2 + (_YY - _CXL) ** 2
_PBASIS = np.stack(
    [np.ones_like(_PX), _PX, _PY, _PX * _PX, _PX * _PY, _PY * _PY],
    axis=-1,
).reshape(-1, 6)
_MEAN_VAR_10 = (10.0 * 10.0 - 1.0) / 12.0
_MEAN_X2_10 = _MEAN_VAR_10 / 100.0


def _intensity_base(A, B):
    p = np.zeros(12, float)
    u0, v0 = _initial_shift(A, B)
    p[0] = u0
    p[6] = v0

    Ac = A[_OFF:_OFF + _Q, _OFF:_OFF + _Q].astype(float)
    Bc = B[_OFF:_OFF + _Q, _OFF:_OFF + _Q].astype(float)
    stages = (
        (1.35, 4, 6.5, False),
        (0.75, 3, 7.5, True),
        (0.0, 3, 7.5, True),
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

        for _ in range(iters):
            U = (p[0] + p[1] * _PX + p[2] * _PY +
                 p[3] * _PX * _PX + p[4] * _PX * _PY + p[5] * _PY * _PY)
            V = (p[6] + p[7] * _PX + p[8] * _PY +
                 p[9] * _PX * _PX + p[10] * _PX * _PY + p[11] * _PY * _PY)

            yy = _YY + V
            xx = _XX + U
            bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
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

            if quadratic:
                D = _PBASIS
                J = np.concatenate(
                    [gxf[:, None] * D, gyf[:, None] * D], axis=1
                )
                H = J.T @ (J * wf[:, None])
                rhs = J.T @ (wf * rf)
                tr = float(np.trace(H)) + 1e-12
                H += np.eye(12) * (2e-4 * tr + 1e-12)
                try:
                    dp = -np.linalg.solve(H, rhs)
                except np.linalg.LinAlgError:
                    dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]
                dp[:6] = np.clip(dp[:6], -0.5, 0.5)
                dp[6:] = np.clip(dp[6:], -0.5, 0.5)
                p[:6] += dp[:6]
                p[6:] += dp[6:]
                if abs(dp[0]) + abs(dp[6]) < 1.5e-3:
                    break
            else:
                D = _PBASIS[:, :3]
                J = np.concatenate(
                    [gxf[:, None] * D, gyf[:, None] * D], axis=1
                )
                H = J.T @ (J * wf[:, None])
                rhs = J.T @ (wf * rf)
                tr = float(np.trace(H)) + 1e-12
                H += np.eye(6) * (2e-4 * tr + 1e-12)
                try:
                    dp = -np.linalg.solve(H, rhs)
                except np.linalg.LinAlgError:
                    dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]
                dp[:3] = np.clip(dp[:3], -0.5, 0.5)
                dp[3:] = np.clip(dp[3:], -0.5, 0.5)
                p[[0, 1, 2, 6, 7, 8]] += dp
                if abs(dp[0]) + abs(dp[3]) < 1.5e-3:
                    break

    u = p[0] + (p[3] + p[5]) * _MEAN_X2_10
    v = p[6] + (p[9] + p[11]) * _MEAN_X2_10
    return p, float(u), float(v)


def _base_eval(p, pts):
    x = (pts[:, 0] - _C0) / 10.0
    y = (pts[:, 1] - _C0) / 10.0
    u = (p[0] + p[1] * x + p[2] * y +
         p[3] * x * x + p[4] * x * y + p[5] * y * y)
    v = (p[6] + p[7] * x + p[8] * y +
         p[9] * x * x + p[10] * x * y + p[11] * y * y)
    return u, v


def _detect(I):
    S = nd.gaussian_filter(I, 0.78, mode='nearest')
    D = S - nd.gaussian_filter(I, 2.7, mode='nearest')
    med = float(np.median(D))
    below = D[D < med]
    if below.size > 30:
        sig = float(np.median(med - below) / 0.67448975)
    else:
        sig = float(np.std(D))
    sig = max(sig, 1e-6)

    mx = nd.maximum_filter(D, size=3, mode='nearest')
    mask = (D > med + 2.9 * sig) & (D >= mx)
    mask[:4, :] = False
    mask[-4:, :] = False
    mask[:, :4] = False
    mask[:, -4:] = False
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros((0, 2), float), np.zeros(0, float)

    pts = []
    snr = []
    offs = np.arange(-2, 3, dtype=float)
    for y, x in zip(ys, xs):
        patch = S[y - 2:y + 3, x - 2:x + 3]
        ring = np.concatenate(
            [patch[0, :], patch[-1, :], patch[1:-1, 0], patch[1:-1, -1]]
        )
        base = float(np.median(ring))
        w = np.maximum(patch - base, 0.0)
        sw = float(w.sum())
        if sw <= 1e-9:
            continue
        dx = float((w.sum(axis=0) * offs).sum() / sw)
        dy = float((w.sum(axis=1) * offs).sum() / sw)
        if abs(dx) > 1.45 or abs(dy) > 1.45:
            continue
        pts.append((float(x) + dx, float(y) + dy))
        snr.append(max(float((D[y, x] - med) / sig), 1.0))

    if not pts:
        return np.zeros((0, 2), float), np.zeros(0, float)
    return np.asarray(pts, float), np.asarray(snr, float)


def _build_grid(ptsB, bs=2.5):
    grid = {}
    for j in range(len(ptsB)):
        x, y = ptsB[j]
        key = (int(np.floor(x / bs)), int(np.floor(y / bs)))
        if key in grid:
            grid[key].append(j)
        else:
            grid[key] = [j]
    return grid


def _match(ptsA, predx, predy, ptsB, radius, grid=None):
    na = len(ptsA)
    nb = len(ptsB)
    if na == 0 or nb == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, float)
    bs = 2.5
    if grid is None:
        grid = _build_grid(ptsB, bs)
    reach = int(np.floor(radius / bs)) + 1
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
        for iy in range(gy - reach, gy + reach + 1):
            for ix in range(gx - reach, gx + reach + 1):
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
    dd = []
    for i in range(na):
        b = best_b[i]
        if b >= 0 and best_a_for_b[b] == i:
            ia.append(i)
            ib.append(b)
            dd.append(np.sqrt(best_d[i]))
    return (np.asarray(ia, int), np.asarray(ib, int),
            np.asarray(dd, float))


def _mode_correction(ptsA, snrA, ptsB, p):
    if len(ptsA) < 12 or len(ptsB) < 12:
        return 0.0, 0.0
    bs = 2.5
    grid = _build_grid(ptsB, bs)
    maxr = 4.5
    bw = 0.75
    nb = int(np.ceil(2.0 * maxr / bw))
    H = np.zeros((nb, nb), float)
    total = 0.0

    ax = ptsA[:, 0] - _C0
    ay = ptsA[:, 1] - _C0
    r2c = ax * ax + ay * ay
    sel = np.where(r2c < 32.0 ** 2)[0]
    if sel.size == 0:
        return 0.0, 0.0

    pu, pv = _base_eval(p, ptsA[sel])
    for k, i in enumerate(sel):
        px = ptsA[i, 0] + pu[k]
        py = ptsA[i, 1] + pv[k]
        gx = int(np.floor(px / bs))
        gy = int(np.floor(py / bs))
        wsp = np.exp(-r2c[i] / (2.0 * 15.0 ** 2))
        for iy in range(gy - 2, gy + 3):
            for ix in range(gx - 2, gx + 3):
                lst = grid.get((ix, iy))
                if lst is None:
                    continue
                for j in lst:
                    rx = float(ptsB[j, 0] - ptsA[i, 0] - pu[k])
                    ry = float(ptsB[j, 1] - ptsA[i, 1] - pv[k])
                    if abs(rx) < maxr and abs(ry) < maxr:
                        bi = int(np.floor((rx + maxr) / bw))
                        bj = int(np.floor((ry + maxr) / bw))
                        if 0 <= bi < nb and 0 <= bj < nb:
                            H[bj, bi] += wsp
                            total += wsp

    if total < 8.0:
        return 0.0, 0.0
    H = nd.gaussian_filter(H, 0.75, mode='constant')
    meanh = float(H.mean())
    jj, ii = np.unravel_index(np.argmax(H), H.shape)
    peak = float(H[jj, ii])
    if peak < 2.2 * max(meanh, 1e-9):
        return 0.0, 0.0

    j0, j1 = max(jj - 1, 0), min(jj + 2, nb)
    i0, i1 = max(ii - 1, 0), min(ii + 2, nb)
    P = H[j0:j1, i0:i1]
    yy, xx = np.mgrid[j0:j1, i0:i1]
    sw = float(P.sum()) + 1e-12
    cx = float((P * xx).sum() / sw)
    cy = float((P * yy).sum() / sw)
    rx = (cx + 0.5) * bw - maxr
    ry = (cy + 0.5) * bw - maxr
    return float(rx), float(ry)


def _robust_fit(M, Y, w0, ridge=2e-4):
    n, k = M.shape
    if n < k:
        return None, None, None
    if np.linalg.matrix_rank(M * np.sqrt(np.maximum(w0, 1e-12))[:, None]) < k:
        return None, None, None

    w = np.maximum(w0, 1e-12)
    coef = None
    rad = None
    for it in range(4):
        sw = np.sqrt(w)
        Mw = M * sw[:, None]
        Yw = Y * sw[:, None]
        A = Mw.T @ Mw
        A += np.eye(k) * (ridge * float(np.trace(A)) + 1e-12)
        try:
            coef = np.linalg.solve(A, Mw.T @ Yw)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(Mw, Yw, rcond=None)[0]
        R = Y - M @ coef
        rad = np.sqrt(R[:, 0] ** 2 + R[:, 1] ** 2)
        sc = max(1.4826 * float(np.median(rad)), 0.035)
        w = w0 / (1.0 + (rad / (2.5 * sc)) ** 2)
    return coef, w, rad


def _global_fit(PA, PB, SA, SB, p):
    if len(PA) < 7:
        return None
    pu, pv = _base_eval(p, PA)
    Y = PB - PA - np.column_stack([pu, pv])
    S = 24.0
    x = (PA[:, 0] - _C0) / S
    y = (PA[:, 1] - _C0) / S
    q = np.clip(np.minimum(SA, SB) / 5.0, 0.35, 1.8) ** 2
    r2 = (PA[:, 0] - _C0) ** 2 + (PA[:, 1] - _C0) ** 2
    wsp = np.exp(-r2 / (2.0 * 42.0 ** 2)) * (r2 < 52.0 ** 2)
    w0 = wsp * q
    use_quad = (len(PA) >= 24)
    if use_quad:
        M = np.stack([np.ones(len(PA)), x, y, x * x, x * y, y * y], axis=1)
    else:
        M = np.stack([np.ones(len(PA)), x, y], axis=1)
    coef, w, rad = _robust_fit(M, Y, w0, ridge=3e-4)
    if coef is None and use_quad:
        M = np.stack([np.ones(len(PA)), x, y], axis=1)
        coef, w, rad = _robust_fit(M, Y, w0, ridge=3e-4)
        use_quad = False
    if coef is None:
        return None
    return (2 if use_quad else 1, S, coef)


def _global_eval(g, pts):
    if g is None:
        return np.zeros(len(pts)), np.zeros(len(pts))
    order, S, coef = g
    x = (pts[:, 0] - _C0) / S
    y = (pts[:, 1] - _C0) / S
    if order == 2:
        M = np.stack([np.ones(len(pts)), x, y, x * x, x * y, y * y], axis=1)
    else:
        M = np.stack([np.ones(len(pts)), x, y], axis=1)
    R = M @ coef
    return R[:, 0], R[:, 1]


def _local_fit(PA, PB, SA, SB, p):
    if len(PA) < 3:
        return None
    rpos = PA - np.array([_C0, _C0])
    rho2 = rpos[:, 0] ** 2 + rpos[:, 1] ** 2
    keep = rho2 < 55.0 ** 2
    if int(keep.sum()) < 3:
        keep = np.ones(len(PA), bool)
    PA = PA[keep]
    PB = PB[keep]
    SA = SA[keep]
    SB = SB[keep]
    rpos = PA - np.array([_C0, _C0])
    rho2 = rpos[:, 0] ** 2 + rpos[:, 1] ** 2

    q = np.clip(np.minimum(SA, SB) / 5.0, 0.35, 1.8) ** 2
    pu, pv = _base_eval(p, PA)
    Y = PB - PA - np.column_stack([pu, pv])

    hlist = (6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0,
             17.0, 20.0, 24.0, 28.0)
    h = hlist[-1]
    sw_sel = 0.0
    for hh in hlist:
        ww = np.exp(-rho2 / (2.0 * hh * hh)) * q
        sw_sel = float(ww.sum())
        h = hh
        if sw_sel >= 18.0:
            break
    wsp = np.exp(-rho2 / (2.0 * h * h))
    w0 = wsp * q
    if float(w0.sum()) < 1.0:
        return None

    x = rpos[:, 0] / h
    y = rpos[:, 1] / h
    use_quad = (sw_sel >= 27.0 and len(PA) >= 9)
    if use_quad:
        M = np.stack([np.ones(len(PA)), x, y, x * x, x * y, y * y], axis=1)
    else:
        M = np.stack([np.ones(len(PA)), x, y], axis=1)
    coef, wf, rad = _robust_fit(M, Y, w0, ridge=4e-4)
    if coef is None and use_quad:
        use_quad = False
        M = np.stack([np.ones(len(PA)), x, y], axis=1)
        coef, wf, rad = _robust_fit(M, Y, w0, ridge=4e-4)
    if coef is None:
        return None

    R = Y - M @ coef
    rr = np.sqrt(R[:, 0] ** 2 + R[:, 1] ** 2)
    sw = float(wf.sum()) + 1e-12
    scatter = float(np.sqrt((wf * rr * rr).sum() / sw))

    if use_quad:
        cmean_u = coef[0, 0] + (coef[3, 0] + coef[5, 0]) * (_MEAN_VAR_10 / (h * h))
        cmean_v = coef[0, 1] + (coef[3, 1] + coef[5, 1]) * (_MEAN_VAR_10 / (h * h))
    else:
        cmean_u = float(coef[0, 0])
        cmean_v = float(coef[0, 1])

    return {
        'order': 2 if use_quad else 1,
        'h': h,
        'coef': coef,
        'cmean': (float(cmean_u), float(cmean_v)),
        'neff': sw,
        'scatter': scatter,
        'n': len(PA),
    }


def _local_eval(loc, pts):
    if loc is None:
        return np.zeros(len(pts)), np.zeros(len(pts))
    h = loc['h']
    x = (pts[:, 0] - _C0) / h
    y = (pts[:, 1] - _C0) / h
    if loc['order'] == 2:
        M = np.stack([np.ones(len(pts)), x, y, x * x, x * y, y * y], axis=1)
    else:
        M = np.stack([np.ones(len(pts)), x, y], axis=1)
    R = M @ loc['coef']
    return R[:, 0], R[:, 1]


def estimate(A, B, G):
    A0 = np.asarray(A, float) - np.asarray(G, float)
    B0 = np.asarray(B, float) - np.asarray(G, float)
    A0 -= np.median(A0)
    B0 -= np.median(B0)

    p, u_base, v_base = _intensity_base(A0, B0)

    ptsA, snrA = _detect(A0)
    ptsB, snrB = _detect(B0)
    if len(ptsA) < 4 or len(ptsB) < 4:
        return u_base, v_base

    gridB = _build_grid(ptsB, 2.5)

    # A local residual mode repairs a poor base predictor before matching.
    mu, mv = _mode_correction(ptsA, snrA, ptsB, p)
    if abs(mu) + abs(mv) > 0.0:
        rr = ((ptsA[:, 0] - _C0) ** 2 + (ptsA[:, 1] - _C0) ** 2)
        taper = np.exp(-rr / (2.0 * 24.0 ** 2))
        au = mu * taper
        av = mv * taper
    else:
        au = np.zeros(len(ptsA))
        av = np.zeros(len(ptsA))

    pu, pv = _base_eval(p, ptsA)
    predx = ptsA[:, 0] + pu + au
    predy = ptsA[:, 1] + pv + av
    ia, ib, _ = _match(ptsA, predx, predy, ptsB, 3.6, grid=gridB)
    if len(ia) < 4:
        return u_base, v_base

    g = _global_fit(ptsA[ia], ptsB[ib], snrA[ia], snrB[ib], p)
    gu_all, gv_all = _global_eval(g, ptsA)

    # Refined correspondence using the coherent global correction.
    predx = ptsA[:, 0] + pu + gu_all
    predy = ptsA[:, 1] + pv + gv_all
    ia2, ib2, _ = _match(ptsA, predx, predy, ptsB, 1.9, grid=gridB)
    if len(ia2) < 4:
        ia2, ib2 = ia, ib
    PA = ptsA[ia2]
    PB = ptsB[ib2]
    SA = snrA[ia2]
    SB = snrB[ib2]

    loc = _local_fit(PA, PB, SA, SB, p)
    if loc is None:
        if g is not None:
            order, S, coef = g
            if order == 2:
                gu = coef[0, 0] + (coef[3, 0] + coef[5, 0]) * (_MEAN_VAR_10 / S ** 2)
                gv = coef[0, 1] + (coef[3, 1] + coef[5, 1]) * (_MEAN_VAR_10 / S ** 2)
            else:
                gu, gv = coef[0, 0], coef[0, 1]
            return float(u_base + 0.6 * gu), float(v_base + 0.6 * gv)
        return u_base, v_base

    # Third coherent pass: use the local field near the centre, global beyond.
    lu_all, lv_all = _local_eval(loc, ptsA)
    rr = ((ptsA[:, 0] - _C0) ** 2 + (ptsA[:, 1] - _C0) ** 2)
    near = rr < max(2.6 * loc['h'], 24.0) ** 2
    cu_pred = np.where(near, lu_all, gu_all)
    cv_pred = np.where(near, lv_all, gv_all)
    predx = ptsA[:, 0] + pu + cu_pred
    predy = ptsA[:, 1] + pv + cv_pred
    ia3, ib3, _ = _match(ptsA, predx, predy, ptsB, 1.45, grid=gridB)

    if len(ia3) >= 4:
        loc2 = _local_fit(ptsA[ia3], ptsB[ib3],
                          snrA[ia3], snrB[ib3], p)
        if loc2 is not None:
            if (loc2['neff'] >= max(3.0, 0.45 * loc['neff']) and
                    loc2['scatter'] <= max(0.45, 1.6 * loc['scatter'] + 0.04)):
                loc = loc2

    cu, cv = loc['cmean']
    neff = loc['neff']
    scatter = loc['scatter']

    alpha_n = float(np.clip((neff - 1.0) / 4.0, 0.0, 1.0))
    alpha_s = float(np.clip((0.80 - scatter) / 0.55, 0.05, 1.0))
    alpha = alpha_n * alpha_s

    return float(u_base + alpha * cu), float(v_base + alpha * cv)
