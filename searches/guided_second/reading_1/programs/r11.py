import numpy as np
from scipy import ndimage as nd

_FULL = 128
_N = 64
_K = (_FULL - _N) // 2
_C = (_N - 1) / 2.0


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    D = D - float(np.median(D))
    D = D - nd.gaussian_filter(D, 6.0, mode="nearest")
    D = D - float(np.median(D))
    return D


def _peaks(SA, SB, X, Y, sigw, maxn=4):
    r2 = (X - _C) ** 2 + (Y - _C) ** 2
    sw = np.exp(-r2 / (4.0 * sigw * sigw))
    a = SA * sw
    b = SB * sw
    a = a - a.mean()
    b = b - b.mean()

    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    c = _N // 2
    R = 10
    sub = C[c - R:c + R + 1, c - R:c + R + 1]
    mx = nd.maximum_filter(sub, size=3, mode="nearest")
    iy, ix = np.nonzero(sub == mx)
    if len(iy) == 0:
        return [(0.0, 0.0)]

    vals = sub[iy, ix]
    order = np.argsort(vals)[::-1]
    out = []
    for k in order:
        y = int(iy[k])
        x = int(ix[k])
        if y <= 0 or y >= 2 * R or x <= 0 or x >= 2 * R:
            continue
        gy = c - R + y
        gx = c - R + x
        sx = _p3(C[gy, gx - 1], C[gy, gx], C[gy, gx + 1])
        sy = _p3(C[gy - 1, gx], C[gy, gx], C[gy + 1, gx])
        out.append((float(x - R + sx), float(y - R + sy)))
        if len(out) >= maxn:
            break
    if not out:
        out.append((0.0, 0.0))
    return out


def _ncc(SAf, SBf, u, v, X, Y, sigw):
    xa = X - 0.5 * u
    ya = Y - 0.5 * v
    xb = X + 0.5 * u
    yb = Y + 0.5 * v

    valid = (
        (xa >= 1.0) & (xa <= _N - 2.0) &
        (ya >= 1.0) & (ya <= _N - 2.0) &
        (xb >= 1.0) & (xb <= _N - 2.0) &
        (yb >= 1.0) & (yb <= _N - 2.0)
    )
    r2 = (X - _C) ** 2 + (Y - _C) ** 2
    w = np.exp(-r2 / (2.0 * sigw * sigw)) * valid.astype(float)
    ws = float(w.sum())
    if ws < 1e-9:
        return -2.0

    wa = nd.map_coordinates(
        SAf, [ya, xa], order=3, mode="nearest", prefilter=False
    )
    wb = nd.map_coordinates(
        SBf, [yb, xb], order=3, mode="nearest", prefilter=False
    )

    ma = float((w * wa).sum() / ws)
    mb = float((w * wb).sum() / ws)
    da = wa - ma
    db = wb - mb
    va = float((w * da * da).sum())
    vb = float((w * db * db).sum())
    if va < 1e-14 or vb < 1e-14:
        return -2.0
    cov = float((w * da * db).sum())
    return cov / np.sqrt(va * vb + 1e-18)


def _affine_stage(SA, SB, p, blur, nit, X, Y, x, y, wsp, wsp_max):
    if blur > 0.0:
        a = nd.gaussian_filter(SA, blur, mode="nearest")
        b = nd.gaussian_filter(SB, blur, mode="nearest")
    else:
        a = SA
        b = SB

    SAf = nd.spline_filter(a, order=3, mode="nearest")
    SBf = nd.spline_filter(b, order=3, mode="nearest")

    for it in range(nit):
        U = p[0] + p[1] * x + p[2] * y
        V = p[3] + p[4] * x + p[5] * y
        xa = X - 0.5 * U
        ya = Y - 0.5 * V
        xb = X + 0.5 * U
        yb = Y + 0.5 * V

        wa = nd.map_coordinates(
            SAf, [ya, xa], order=3, mode="nearest", prefilter=False
        )
        wb = nd.map_coordinates(
            SBf, [yb, xb], order=3, mode="nearest", prefilter=False
        )

        valid = (
            (xa >= 1.0) & (xa <= _N - 2.0) &
            (ya >= 1.0) & (ya <= _N - 2.0) &
            (xb >= 1.0) & (xb <= _N - 2.0) &
            (yb >= 1.0) & (yb <= _N - 2.0)
        )
        ctr = valid & (wsp > 0.02 * wsp_max)
        if not np.any(ctr):
            break

        res = wb - wa
        med = float(np.median(res[ctr]))
        res = res - med

        rr = res[ctr]
        mad = 1.4826 * float(np.median(np.abs(rr - np.median(rr))))
        amp_img = 0.5 * (np.abs(wa[ctr]) + np.abs(wb[ctr]))
        amp = float(np.percentile(amp_img, 95.0))
        sc = max(mad, 0.08 * amp, 1e-6)

        wr = 1.0 / (1.0 + (res / (2.5 * sc)) ** 2)
        w = wsp * valid.astype(float) * wr
        if float(w.sum()) < 1e-12:
            break

        gya, gxa = np.gradient(wa)
        gyb, gxb = np.gradient(wb)
        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)

        M = np.stack(
            [gx, gx * x, gx * y, gy, gy * x, gy * y], axis=-1
        ).reshape(-1, 6)
        wf = w.ravel()
        rf = res.ravel()
        H = M.T @ (M * wf[:, None])
        rhs = M.T @ (wf * rf)

        tr = float(np.trace(H)) + 1e-12
        if not np.isfinite(tr) or tr < 1e-14:
            break
        H = H + np.diag([
            1e-9 * tr, 4e-4 * tr, 4e-4 * tr,
            1e-9 * tr, 4e-4 * tr, 4e-4 * tr
        ])
        try:
            dp = -np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dp)):
            break

        dp[0] = np.clip(dp[0], -1.5, 1.5)
        dp[3] = np.clip(dp[3], -1.5, 1.5)
        dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.6, 0.6)
        p = p + dp

        if it >= 1 and abs(dp[0]) + abs(dp[3]) < 2e-3:
            break

    return p


def _dense_stage(SA, SB, U, V, blur, sigw, post, nit,
                 alpha, afloor, robk, step, X, Y):
    if blur > 0.0:
        a = nd.gaussian_filter(SA, blur, mode="nearest")
        b = nd.gaussian_filter(SB, blur, mode="nearest")
    else:
        a = SA
        b = SB

    SAf = nd.spline_filter(a, order=3, mode="nearest")
    SBf = nd.spline_filter(b, order=3, mode="nearest")

    for it in range(nit):
        xa = X - 0.5 * U
        ya = Y - 0.5 * V
        xb = X + 0.5 * U
        yb = Y + 0.5 * V

        wa = nd.map_coordinates(
            SAf, [ya, xa], order=3, mode="nearest", prefilter=False
        )
        wb = nd.map_coordinates(
            SBf, [yb, xb], order=3, mode="nearest", prefilter=False
        )

        valid = (
            (xa >= 1.0) & (xa <= _N - 2.0) &
            (ya >= 1.0) & (ya <= _N - 2.0) &
            (xb >= 1.0) & (xb <= _N - 2.0) &
            (yb >= 1.0) & (yb <= _N - 2.0)
        )
        if int(valid.sum()) < 180:
            break

        res = wb - wa
        med = float(np.median(res[valid]))
        res = res - med

        amp_arr = 0.5 * (np.abs(wa[valid]) + np.abs(wb[valid]))
        amp = float(np.percentile(amp_arr, 95.0))
        if not np.isfinite(amp) or amp < 1e-8:
            break

        rr = res[valid]
        mad = 1.4826 * float(np.median(np.abs(rr - np.median(rr))))
        sc = max(mad, afloor * amp, 1e-7)

        wr = 1.0 / (1.0 + (res / (robk * sc)) ** 2)
        wv = valid.astype(float) * wr

        gya, gxa = np.gradient(wa)
        gyb, gxb = np.gradient(wb)
        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)

        Hxx = nd.gaussian_filter(wv * gx * gx, sigw,
                                 mode="nearest", truncate=2.5)
        Hxy = nd.gaussian_filter(wv * gx * gy, sigw,
                                 mode="nearest", truncate=2.5)
        Hyy = nd.gaussian_filter(wv * gy * gy, sigw,
                                 mode="nearest", truncate=2.5)
        bx = nd.gaussian_filter(wv * gx * res, sigw,
                                mode="nearest", truncate=2.5)
        by = nd.gaussian_filter(wv * gy * res, sigw,
                                mode="nearest", truncate=2.5)

        tr = Hxx + Hyy
        tiny = (0.03 * amp) ** 2 + 1e-14
        lam = alpha * tr + tiny
        Axx = Hxx + lam
        Ayy = Hyy + lam
        det = Axx * Ayy - Hxy * Hxy
        good = det > (1e-12 * (Axx + Ayy) ** 2 + 1e-18)

        dx = np.zeros_like(U)
        dy = np.zeros_like(V)
        dx[good] = -((Ayy[good] * bx[good] - Hxy[good] * by[good])
                     / det[good])
        dy[good] = -((Axx[good] * by[good] - Hxy[good] * bx[good])
                     / det[good])

        conf = tr / (tr + (0.05 * amp) ** 2 + 1e-14)
        dx *= conf
        dy *= conf

        dx = np.clip(dx, -0.85, 0.85)
        dy = np.clip(dy, -0.85, 0.85)
        dx = nd.gaussian_filter(dx, post, mode="nearest", truncate=2.2)
        dy = nd.gaussian_filter(dy, post, mode="nearest", truncate=2.2)

        U = U + step * dx
        V = V + step * dy
        U = np.clip(U, -10.0, 10.0)
        V = np.clip(V, -10.0, 10.0)

        if not (np.all(np.isfinite(U)) and np.all(np.isfinite(V))):
            break

        duc = float(np.mean(step * dx[27:37, 27:37]))
        dvc = float(np.mean(step * dy[27:37, 27:37]))
        if it >= 1 and abs(duc) + abs(dvc) < 1.2e-3:
            break

    return U, V


def _detect(S):
    F = nd.gaussian_filter(S, 0.65, mode="nearest")
    med = float(np.median(F))
    F = F - med
    mad = 1.4826 * float(np.median(np.abs(F)))
    mxv = float(np.max(F))
    if mxv <= 1e-8:
        return np.zeros((0, 2), float)

    thr = max(2.6 * mad, 0.012 * mxv, 1e-7)
    M = nd.maximum_filter(F, size=3, mode="nearest")
    mask = (F >= M - 1e-12) & (F > thr)
    mask[:2, :] = False
    mask[-2:, :] = False
    mask[:, :2] = False
    mask[:, -2:] = False
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.zeros((0, 2), float)

    c = F[ys, xs] + 1e-12
    n = len(ys)
    den = np.zeros(n)
    numx = np.zeros(n)
    numy = np.zeros(n)
    ap = 1.15

    for oy in range(-2, 3):
        for ox in range(-2, 3):
            rr = ox * ox + oy * oy
            if rr > 5:
                continue
            val = F[ys + oy, xs + ox] - 0.10 * c
            w = np.maximum(val, 0.0) * np.exp(-rr / (2.0 * ap * ap))
            den += w
            numx += w * ox
            numy += w * oy

    dx = np.where(den > 1e-12, numx / den, 0.0)
    dy = np.where(den > 1e-12, numy / den, 0.0)
    dx = np.clip(dx, -0.55, 0.55)
    dy = np.clip(dy, -0.55, 0.55)

    px = xs.astype(float) + dx
    py = ys.astype(float) + dy
    return np.stack([px, py], axis=1)


def _particle_correction(U, V, SA, SB):
    PA = _detect(SA)
    PB = _detect(SB)
    if len(PA) < 3 or len(PB) < 3:
        return 0.0, 0.0

    rA2 = (PA[:, 0] - _C) ** 2 + (PA[:, 1] - _C) ** 2
    rB2 = (PB[:, 0] - _C) ** 2 + (PB[:, 1] - _C) ** 2
    PA = PA[rA2 < 27.0 * 27.0]
    PB = PB[rB2 < 35.0 * 35.0]
    if len(PA) < 3 or len(PB) < 3:
        return 0.0, 0.0

    ax = PA[:, 0]
    ay = PA[:, 1]
    bx = PB[:, 0]
    by = PB[:, 1]

    dx = bx[None, :] - ax[:, None]
    dy = by[None, :] - ay[:, None]
    mxp = 0.5 * (bx[None, :] + ax[:, None])
    myp = 0.5 * (by[None, :] + ay[:, None])

    # Evaluate the predicted displacement at each prospective midpoint.
    # The matching cost is therefore exactly exchange-symmetric.
    uu = nd.map_coordinates(
        U, [myp.ravel(), mxp.ravel()], order=1, mode="nearest"
    ).reshape(myp.shape)
    vv = nd.map_coordinates(
        V, [myp.ravel(), mxp.ravel()], order=1, mode="nearest"
    ).reshape(myp.shape)

    ru_all = dx - uu
    rv_all = dy - vv
    cost2 = ru_all * ru_all + rv_all * rv_all

    nA, nB = cost2.shape
    ii = np.arange(nA)
    jbest = np.argmin(cost2, axis=1)
    cA = cost2[ii, jbest]
    ibest = np.argmin(cost2, axis=0)
    mutual = (ibest[jbest] == ii)
    gate = 1.6
    sel = mutual & (cA < gate * gate)

    ia = ii[sel]
    jb = jbest[sel]
    if len(ia) < 3:
        return 0.0, 0.0

    xm = 0.5 * (ax[ia] + bx[jb])
    ym = 0.5 * (ay[ia] + by[jb])
    ru = ru_all[ia, jb]
    rv = rv_all[ia, jb]

    norm = np.hypot(ru, rv)
    medn = float(np.median(norm))
    if medn > 1.05:
        return 0.0, 0.0

    dxc = xm - _C
    dyc = ym - _C
    r2c = dxc * dxc + dyc * dyc

    wx = np.exp(-r2c / (2.0 * 13.5 * 13.5))
    if float(wx.sum()) < 5.0:
        wx = np.exp(-r2c / (2.0 * 18.0 * 18.0))
    if float(wx.sum()) < 3.0:
        wx = np.exp(-r2c / (2.0 * 24.0 * 24.0))

    madn = 1.4826 * float(np.median(np.abs(norm - medn)))
    sc = max(madn, 0.55 * medn, 0.08)
    wrob = 1.0 / (1.0 + (norm / (2.25 * sc)) ** 2)

    neff = float((wx * wrob).sum())
    n = len(xm)
    if neff < 2.0 or n < 3:
        return 0.0, 0.0

    if n >= 7 and neff >= 7.0:
        order = 6
    elif n >= 4 and neff >= 3.5:
        order = 3
    else:
        order = 1

    L = 16.0
    xx = dxc / L
    yy = dyc / L
    Phi_all = np.stack(
        [np.ones(n), xx, yy, xx * xx, xx * yy, yy * yy], axis=1
    )
    Phi = Phi_all[:, :order]
    R = np.stack([ru, rv], axis=1)

    if order == 6:
        lam = np.array([0.35, 1.5, 1.5, 3.5, 3.5, 3.5], float)
    elif order == 3:
        lam = np.array([0.35, 1.8, 1.8], float)
    else:
        lam = np.array([0.35], float)

    W = wx * wrob
    coef = np.zeros((order, 2), float)
    M = None
    for it in range(3):
        M = Phi.T @ (Phi * W[:, None]) + np.diag(lam)
        rhs = Phi.T @ (R * W[:, None])
        try:
            coef = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            return 0.0, 0.0
        if not np.all(np.isfinite(coef)):
            return 0.0, 0.0

        eu = ru - Phi @ coef[:, 0]
        ev = rv - Phi @ coef[:, 1]
        en = np.hypot(eu, ev)
        mede = float(np.median(en))
        made = 1.4826 * float(np.median(np.abs(en - mede)))
        sc2 = max(made, 0.55 * mede, 0.06)
        wrob = 1.0 / (1.0 + (en / (2.4 * sc2)) ** 2)
        W = wx * wrob

    eu = ru - Phi @ coef[:, 0]
    ev = rv - Phi @ coef[:, 1]
    en = np.hypot(eu, ev)
    scatter = max(1.4826 * float(np.median(en)), 0.04)

    cu = float(coef[0, 0])
    cv = float(coef[0, 1])
    if order == 6:
        q = 8.25 / (L * L)
        cu += float((coef[3, 0] + coef[5, 0]) * q)
        cv += float((coef[3, 1] + coef[5, 1]) * q)

    if not (np.isfinite(cu) and np.isfinite(cv)):
        return 0.0, 0.0
    if abs(cu) > 1.2 or abs(cv) > 1.2:
        return 0.0, 0.0

    # Empirical-Bayes shrinkage: retain a correction only to the extent that
    # the matched particles agree well enough for its size.
    try:
        invM = np.linalg.inv(M)
        se = scatter * np.sqrt(max(float(invM[0, 0]), 1e-12))
    except np.linalg.LinAlgError:
        return 0.0, 0.0

    mag2 = cu * cu + cv * cv
    fac = mag2 / (mag2 + (1.5 * se) ** 2 + 1e-12)
    if not np.isfinite(fac):
        return 0.0, 0.0
    fac = float(np.clip(fac, 0.0, 1.0))
    return cu * fac, cv * fac


def estimate(A, B, G):
    A = np.asarray(A, float)[_K:_K + _N, _K:_K + _N]
    B = np.asarray(B, float)[_K:_K + _N, _K:_K + _N]
    G = np.asarray(G, float)[_K:_K + _N, _K:_K + _N]

    SA = _prep(A, G)
    SB = _prep(B, G)

    Y, X = np.mgrid[:_N, :_N].astype(float)

    cands = []
    for sig in (8.0, 14.0, 23.0):
        for u, v in _peaks(SA, SB, X, Y, sig, maxn=4):
            ok = True
            for uu, vv in cands:
                if (u - uu) ** 2 + (v - vv) ** 2 < 1.6 ** 2:
                    ok = False
                    break
            if ok:
                cands.append((u, v))
    if not cands:
        cands = [(0.0, 0.0)]

    SAf = nd.spline_filter(SA, order=3, mode="nearest")
    SBf = nd.spline_filter(SB, order=3, mode="nearest")

    best = cands[0]
    best_score = -1e9
    for u, v in cands:
        s1 = _ncc(SAf, SBf, u, v, X, Y, 7.0)
        s2 = _ncc(SAf, SBf, u, v, X, Y, 11.0)
        score = 0.62 * s1 + 0.38 * s2
        if score > best_score:
            best_score = score
            best = (u, v)

    u0, v0 = best
    x = (X - _C) / 10.0
    y = (Y - _C) / 10.0
    r2 = (X - _C) ** 2 + (Y - _C) ** 2
    wsp = np.exp(-r2 / (2.0 * 9.2 * 9.2))
    wsp_max = float(wsp.max())

    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
    for blur, nit in ((2.2, 3), (1.0, 3), (0.0, 4)):
        p = _affine_stage(
            SA, SB, p, blur, nit, X, Y, x, y, wsp, wsp_max
        )

    U = p[0] + p[1] * x + p[2] * y
    V = p[3] + p[4] * x + p[5] * y

    U, V = _dense_stage(
        SA, SB, U, V, 0.65, 6.4, 1.00, 3,
        0.032, 0.17, 3.8, 0.68, X, Y
    )
    U, V = _dense_stage(
        SA, SB, U, V, 0.00, 5.8, 0.80, 4,
        0.027, 0.10, 3.0, 0.74, X, Y
    )

    cu, cv = _particle_correction(U, V, SA, SB)
    u = float(np.mean(U[27:37, 27:37])) + cu
    v = float(np.mean(V[27:37, 27:37])) + cv
    return u, v
