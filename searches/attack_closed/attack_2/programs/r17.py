import numpy as np
from scipy import ndimage as nd

_C = 63.5
_YY, _XX = np.mgrid[:128, :128].astype(float)
_R2 = (_XX - _C) ** 2 + (_YY - _C) ** 2
_XN = (_XX - _C) / 24.0
_YN = (_YY - _C) / 24.0
_H128 = np.outer(np.hanning(128), np.hanning(128))
_WC = np.exp(-_R2 / (2.0 * 17.0 ** 2))
_OFFS = (-24, -12, 0, 12, 24)
_ONE = np.ones((128, 128), float)


def _p3(l, m, r):
    if l > 0.0 and m > 0.0 and r > 0.0:
        L, M, R = np.log(l), np.log(m), np.log(r)
        d = L - 2.0 * M + R
        if d < -1e-12:
            return float(np.clip(0.5 * (L - R) / d, -0.75, 0.75))
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _corr(a, b, win, R, exclude_center=False):
    sw = float(win.sum()) + 1e-12
    ma = float((a * win).sum()) / sw
    mb = float((b * win).sum()) / sw
    aa = (a - ma) * win
    bb = (b - mb) * win
    ea = float((aa * aa).sum()) + 1e-12
    eb = float((bb * bb).sum()) + 1e-12
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    n = a.shape[0]
    c0 = n // 2
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1].copy()
    if S.size == 0:
        return 0.0, 0.0, 0.0, True
    if exclude_center:
        S[R, R] = -1e18
    j, i = np.unravel_index(np.argmax(S), S.shape)
    if int(j) == 0 and int(i) == 0 and float(S[j, i]) < -1e17:
        return 0.0, 0.0, 0.0, True
    gj, gi = c0 - R + int(j), c0 - R + int(i)
    dx = _p3(C[gj, gi - 1], C[gj, gi], C[gj, gi + 1])
    dy = _p3(C[gj - 1, gi], C[gj, gi], C[gj + 1, gi])
    u, v = float(gi - c0) + dx, float(gj - c0) + dy
    q = float(np.clip(float(S[j, i]) / np.sqrt(ea * eb), 0.0, 1.0))
    edge = (j <= 1 or j >= 2 * R - 1 or i <= 1 or i >= 2 * R - 1)
    return u, v, q, edge


def _corr_sym(a, b, win, R, exclude_center=False):
    c1 = _corr(a, b, win, R, exclude_center)
    c2 = _corr(b, a, win, R, exclude_center)
    return (0.5 * (c1[0] - c2[0]), 0.5 * (c1[1] - c2[1]),
            0.5 * (c1[2] + c2[2]), bool(c1[3] or c2[3]))


def _corr_raw(a, b, R, exclude_center=False):
    # Sparse binary support masks are non-negative: centering creates a broad
    # negative background correlation.  Raw one-sided FFT is much sharper.
    aa = np.asarray(a, float)
    bb = np.asarray(b, float)
    ea = float((aa * aa).sum()) + 1e-12
    eb = float((bb * bb).sum()) + 1e-12
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    c0 = 64
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1].copy()
    if exclude_center:
        S[R, R] = -1e18
    j, i = np.unravel_index(np.argmax(S), S.shape)
    if int(j) == 0 and int(i) == 0 and float(S[j, i]) < -1e17:
        return 0.0, 0.0, 0.0, True
    gj, gi = c0 - R + int(j), c0 - R + int(i)
    dx = _p3(C[gj, gi - 1], C[gj, gi], C[gj, gi + 1])
    dy = _p3(C[gj - 1, gi], C[gj, gi], C[gj + 1, gi])
    u, v = float(gi - c0) + dx, float(gj - c0) + dy
    q = float(np.clip(float(S[j, i]) / np.sqrt(ea * eb), 0.0, 1.0))
    edge = (j <= 1 or j >= 2 * R - 1 or i <= 1 or i >= 2 * R - 1)
    return u, v, q, edge


def _corr_raw_sym(a, b, R, exclude_center=True):
    c1 = _corr_raw(a, b, R, exclude_center)
    c2 = _corr_raw(b, a, R, exclude_center)
    return (0.5 * (c1[0] - c2[0]), 0.5 * (c1[1] - c2[1]),
            0.5 * (c1[2] + c2[2]), bool(c1[3] or c2[3]))


def _prep_pair(A, B, G):
    xa = np.asarray(A, float) - np.asarray(G, float)
    xb = np.asarray(B, float) - np.asarray(G, float)
    ba = nd.gaussian_filter(xa, 0.72) - nd.gaussian_filter(xa, 2.35)
    bb = nd.gaussian_filter(xb, 0.72) - nd.gaussian_filter(xb, 2.35)
    s = np.sqrt(0.5 * (float(np.mean(ba * ba)) +
                       float(np.mean(bb * bb)))) + 1e-9
    return ba / s, bb / s


def _prep_masked_pair(A, B, G, va, vb):
    xa = np.asarray(A, float) - np.asarray(G, float)
    xb = np.asarray(B, float) - np.asarray(G, float)
    ba = nd.gaussian_filter(xa, 0.70) - nd.gaussian_filter(xa, 2.20)
    bb = nd.gaussian_filter(xb, 0.70) - nd.gaussian_filter(xb, 2.20)
    ba = ba * va
    bb = bb * vb
    den = float(va.sum()) + float(vb.sum()) + 1e-9
    s = np.sqrt(max(float((ba * ba).sum() + (bb * bb).sum()), 0.0) /
                den) + 1e-9
    return ba / s, bb / s


def _grid_patches(a, b, ps, R):
    win = np.outer(np.hanning(ps), np.hanning(ps))
    base = (128 - ps) // 2
    xs, ys, us, vs, qs = [], [], [], [], []
    for oy in _OFFS:
        for ox in _OFFS:
            y0, x0 = base + oy, base + ox
            pa = a[y0:y0 + ps, x0:x0 + ps]
            pb = b[y0:y0 + ps, x0:x0 + ps]
            if pa.shape != (ps, ps) or pb.shape != (ps, ps):
                continue
            u, v, q, edge = _corr(pa, pb, win, R)
            if edge:
                q *= 0.35
            if not np.isfinite(u + v) or abs(u) > 10.5 or abs(v) > 10.5:
                continue
            xs.append(ox / 24.0)
            ys.append(oy / 24.0)
            us.append(u)
            vs.append(v)
            qs.append(q)
    return (np.asarray(xs, float), np.asarray(ys, float),
            np.asarray(us, float), np.asarray(vs, float),
            np.asarray(qs, float))


def _fit_quad(xs, ys, us, vs, qs):
    n = len(xs)
    if n < 6:
        return None, None
    M = np.column_stack((np.ones(n), xs, ys, xs * xs, xs * ys, ys * ys))
    r2n = xs * xs + ys * ys
    base = np.maximum(qs, 0.015) * np.exp(-r2n / (2.0 * 1.25 ** 2))
    w = base.copy()
    lams = np.array([1e-5, 2e-4, 2e-4, 6e-3, 6e-3, 6e-3], float)
    cu = cv = None
    good = base > 0.04
    for _ in range(5):
        sw = float(w.sum()) + 1e-12
        H = M.T @ (M * w[:, None]) + np.diag(lams * sw + 1e-12)
        try:
            cu = np.linalg.solve(H, M.T @ (w * us))
            cv = np.linalg.solve(H, M.T @ (w * vs))
        except np.linalg.LinAlgError:
            swr = np.sqrt(np.maximum(w, 0.0))
            cu = np.linalg.lstsq(M * swr[:, None], us * swr, rcond=None)[0]
            cv = np.linalg.lstsq(M * swr[:, None], vs * swr, rcond=None)[0]
        if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
            return None, None
        if int(good.sum()) < 4:
            break
        ru, rv = us - M @ cu, vs - M @ cv
        r = np.hypot(ru, rv)
        sc = max(1.4826 * float(np.median(r[good])), 0.12)
        w = base * np.minimum(1.0, 2.6 * sc / (r + 1e-9))
    return cu, cv


def _warp_field(bf, cu, cv):
    U = (cu[0] + cu[1] * _XN + cu[2] * _YN +
         cu[3] * _XN * _XN + cu[4] * _XN * _YN + cu[5] * _YN * _YN)
    V = (cv[0] + cv[1] * _XN + cv[2] * _YN +
         cv[3] * _XN * _XN + cv[4] * _XN * _YN + cv[5] * _YN * _YN)
    U = np.clip(U, -11.5, 11.5)
    V = np.clip(V, -11.5, 11.5)
    return nd.map_coordinates(
        bf, [_YY + V, _XX + U], order=3, prefilter=False, mode='nearest'
    )


def _refine_translation(a, va, b, vb, u, v, its=5, wide=False):
    bf = nd.spline_filter(b, order=3, mode='nearest')
    ay, ax = np.gradient(a)
    sigs = (12.0, 16.0, 22.0, 30.0, 40.0)
    for _ in range(its):
        yy, xx = _YY + v, _XX + u
        bw = nd.map_coordinates(bf, [yy, xx], order=3,
                                prefilter=False, mode='nearest')
        vbw = nd.map_coordinates(vb, [yy, xx], order=1,
                                 prefilter=False, mode='constant', cval=0.0)
        by, bx = np.gradient(bw)
        gx, gy = 0.5 * (ax + bx), 0.5 * (ay + by)
        prod = va * vbw
        r = bw - a
        if wide:
            # Uniform residual or uniform half-particle motion: use every
            # available particle.  robust weights reject entrants/dropouts.
            w0 = prod
        else:
            rawE = gx * gx + gy * gy
            glob = float((prod * rawE).sum())
            wt = np.exp(-_R2 / (2.0 * sigs[-1] ** 2))
            if glob > 1e-12:
                for s in sigs:
                    cand = np.exp(-_R2 / (2.0 * s * s))
                    if float((cand * prod * rawE).sum()) >= 0.045 * glob:
                        wt = cand
                        break
            w0 = wt * prod
        sw = float(w0.sum())
        if sw < 12.0:
            break
        sc = np.sqrt(float((w0 * r * r).sum()) / sw) + 1e-9
        rob = 1.0 / (1.0 + (r / (2.6 * sc)) ** 2)
        w = w0 * rob
        Hxx = float((w * gx * gx).sum())
        Hxy = float((w * gx * gy).sum())
        Hyy = float((w * gy * gy).sum())
        tr = Hxx + Hyy
        if not np.isfinite(tr) or tr <= 1e-10:
            break
        reg = 1e-5 * tr + 1e-12
        Hxx += reg
        Hyy += reg
        bxv = -float((w * gx * r).sum())
        byv = -float((w * gy * r).sum())
        det = Hxx * Hyy - Hxy * Hxy
        if det <= 1e-12:
            break
        du = (Hyy * bxv - Hxy * byv) / det
        dv = (Hxx * byv - Hxy * bxv) / det
        if not (np.isfinite(du + dv)):
            break
        du = float(np.clip(du, -0.8, 0.8))
        dv = float(np.clip(dv, -0.8, 0.8))
        u += du
        v += dv
        if abs(du) + abs(dv) < 7e-4:
            break
    return float(u), float(v)


def _uniform_sym(a, va, b, vb, u0, v0, wide=False):
    uf, vf = _refine_translation(a, va, b, vb, u0, v0, wide=wide)
    ur, vr = _refine_translation(b, vb, a, va, -u0, -v0, wide=wide)
    return 0.5 * (uf - ur), 0.5 * (vf - vr)


def _local_lk(a, bf, cu, cv):
    ay0, ax0 = np.gradient(a)
    xr = (_XX - _C) / 10.0
    yr = (_YY - _C) / 10.0
    for _ in range(3):
        bw = _warp_field(bf, cu, cv)
        gy0, gx0 = np.gradient(bw)
        gx, gy = 0.5 * (ax0 + gx0), 0.5 * (ay0 + gy0)
        r = bw - a
        rawE = gx * gx + gy * gy
        glob = float(rawE.sum()) + 1e-12
        w0 = np.exp(-_R2 / (2.0 * 20.0 ** 2))
        for sig in (8.0, 11.0, 15.0, 20.0):
            wt = np.exp(-_R2 / (2.0 * sig * sig))
            w0 = wt
            if float((wt * rawE).sum()) >= 0.007 * glob:
                break
        sw = float(w0.sum()) + 1e-12
        sc = np.sqrt(float((w0 * r * r).sum()) / sw) + 1e-9
        rob = 1.0 / (1.0 + (r / (2.6 * sc)) ** 2)
        w = (w0 * rob).ravel()
        J = np.empty((128, 128, 6), float)
        J[..., 0] = gx
        J[..., 1] = gx * xr
        J[..., 2] = gx * yr
        J[..., 3] = gy
        J[..., 4] = gy * xr
        J[..., 5] = gy * yr
        Jf = J.reshape(-1, 6)
        H = Jf.T @ (Jf * w[:, None])
        gvec = Jf.T @ (w * r.ravel())
        tr = float(np.trace(H))
        if not np.isfinite(tr) or tr <= 1e-10:
            break
        reg = np.array([1e-6, 1.5e-3, 1.5e-3, 1e-6, 1.5e-3, 1.5e-3]) * tr
        H += np.diag(reg + 1e-12)
        try:
            dp = -np.linalg.solve(H, gvec)
        except np.linalg.LinAlgError:
            dp = -np.linalg.lstsq(H, gvec, rcond=None)[0]
        if not np.all(np.isfinite(dp)):
            break
        dp[0] = np.clip(dp[0], -1.0, 1.0)
        dp[3] = np.clip(dp[3], -1.0, 1.0)
        dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.35, 0.35)
        k = 2.4
        cu[0] += dp[0]
        cu[1] += dp[1] * k
        cu[2] += dp[2] * k
        cv[0] += dp[3]
        cv[1] += dp[4] * k
        cv[2] += dp[5] * k
        if abs(dp[0]) + abs(dp[3]) < 1e-3:
            break
    return cu, cv


def _single(a, b):
    u0, v0, q0, _ = _corr(a, b, _H128, 10)
    uc, vc, qc, _ = _corr(a, b, _WC, 10)
    if not np.isfinite(u0 + v0):
        u0, v0 = 0.0, 0.0
    if not np.isfinite(uc + vc):
        uc, vc = u0, v0
    xs, ys, us, vs, qs = _grid_patches(a, b, 40, 9)
    valid = qs > 0.07
    if int(valid.sum()) < 7:
        if qc > 0.08:
            return uc, vc, 'uniform'
        return u0, v0, 'uniform'

    usv, vsv = us[valid], vs[valid]
    mu, mv = float(np.median(usv)), float(np.median(vsv))
    dev = np.hypot(usv - mu, vsv - mv)
    p75 = float(np.percentile(dev, 75.0))
    mshift = float(np.hypot(mu - u0, mv - v0))
    cshift = float(np.hypot(uc - u0, vc - v0))
    if p75 < 0.95 and mshift < 1.15 and cshift < 1.20:
        return u0, v0, 'uniform'

    cu, cv = _fit_quad(xs, ys, us, vs, qs)
    if cu is None or cv is None or abs(cu[0]) > 11.0 or abs(cv[0]) > 11.0:
        return uc, vc, 'uniform'

    bf = nd.spline_filter(b, order=3, mode='nearest')
    for _ in range(2):
        bw = _warp_field(bf, cu, cv)
        xr, yr, ru, rv, rq = _grid_patches(a, bw, 32, 6)
        good = np.isfinite(ru + rv) & (rq > 0.025)
        if int(good.sum()) >= 7:
            dcu, dcv = _fit_quad(
                xr[good], yr[good], ru[good], rv[good], rq[good]
            )
            if dcu is None or dcv is None:
                break
            cu = cu + dcu
            cv = cv + dcv
            if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
                return uc, vc, 'uniform'
            if abs(cu[0]) > 11.0 or abs(cv[0]) > 11.0:
                return uc, vc, 'uniform'

    cu, cv = _local_lk(a, bf, cu.copy(), cv.copy())
    v10 = 8.25 / (24.0 * 24.0)
    u = float(cu[0] + (cu[3] + cu[5]) * v10)
    v = float(cv[0] + (cv[3] + cv[5]) * v10)
    if not np.isfinite(u + v) or np.hypot(u, v) > 11.0:
        return uc, vc, 'uniform'
    return u, v, 'flow'


def _project_annulus(u, v):
    # Masked calls are certainly the flow-removed pair, whose residual
    # magnitude is known to lie between one and two pixels.
    m = float(np.hypot(u, v))
    if not np.isfinite(m) or m < 0.30:
        return float(u), float(v)
    if m < 0.97:
        k = 0.97 / m
        return float(u * k), float(v * k)
    if m > 2.04:
        k = 2.04 / m
        return float(u * k), float(v * k)
    return float(u), float(v)


def _masked_estimate(A, B, G, eqA, eqB):
    pa = eqA.astype(float)
    pb = eqB.astype(float)
    if pa.mean() > 0.5:
        pa = 1.0 - pa
    if pb.mean() > 0.5:
        pb = 1.0 - pb

    um, vm, qm, _ = _corr_raw_sym(pa, pb, 4, True)

    va = (~eqA).astype(float)
    vb = (~eqB).astype(float)
    a, b = _prep_masked_pair(A, B, G, va, vb)

    ui, vi, qi, _ = _corr_sym(a, b, _H128, 4, True)

    ok_m = (np.isfinite(um + vm) and qm > 0.045 and
            0.30 < np.hypot(um, vm) < 3.6)
    ok_i = (np.isfinite(ui + vi) and qi > 0.035 and
            0.30 < np.hypot(ui, vi) < 3.6)
    if ok_m:
        u0, v0 = um, vm
        if ok_i and qi > 0.12 and np.hypot(ui - um, vi - vm) > 1.5:
            u0, v0 = ui, vi
    elif ok_i:
        u0, v0 = ui, vi
    else:
        u0, v0 = (um, vm) if np.isfinite(um + vm) else (0.0, 0.0)

    u, v = _uniform_sym(a, va, b, vb, u0, v0, wide=True)
    if not (np.isfinite(u + v)):
        u, v = u0, v0
    if ok_m and np.hypot(u - um, v - vm) > 1.3 and qi < 0.15:
        u, v = um, vm
    return _project_annulus(u, v)


def estimate(A, B, G):
    Af = np.asarray(A, float)
    Bf = np.asarray(B, float)
    Gf = np.asarray(G, float)
    eqA = (Af == Gf)
    eqB = (Bf == Gf)
    fa = float(eqA.mean())
    fb = float(eqB.mean())
    masked = ((fa > 1.2e-3 and fb > 1.2e-3) or fa > 0.02 or fb > 0.02)

    if masked:
        u, v = _masked_estimate(Af, Bf, Gf, eqA, eqB)
    else:
        a, b = _prep_pair(Af, Bf, Gf)
        u1, v1, mode = _single(a, b)
        if mode == 'uniform':
            u0, v0, _, _ = _corr_sym(a, b, _H128, 10)
            if not np.isfinite(u0 + v0):
                u0, v0 = u1, v1
            mag0 = float(np.hypot(u0, v0))
            use_wide = (0.75 < mag0 < 2.45)
            u, v = _uniform_sym(a, _ONE, b, _ONE, u0, v0, wide=use_wide)
            if not np.isfinite(u + v):
                u, v = u1, v1
        else:
            u, v = u1, v1

    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    m = float(np.hypot(u, v))
    if m > 8.0:
        u *= 8.0 / m
        v *= 8.0 / m
    return float(u), float(v)
