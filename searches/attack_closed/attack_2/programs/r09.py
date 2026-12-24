import numpy as np
from scipy import ndimage as nd

_C = 63.5
_YY, _XX = np.mgrid[:128, :128].astype(float)
_R2 = (_XX - _C) ** 2 + (_YY - _C) ** 2
_XN = (_XX - _C) / 24.0
_YN = (_YY - _C) / 24.0
_H128 = np.outer(np.hanning(128), np.hanning(128))
_WT = np.exp(-_R2 / (2.0 * 50.0 ** 2))
_WC = np.exp(-_R2 / (2.0 * 17.0 ** 2))
_OFFS = (-24, -12, 0, 12, 24)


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


def _prep_plain(I, G):
    x = np.asarray(I, float) - np.asarray(G, float)
    x = x - float(np.median(x))
    bp = nd.gaussian_filter(x, 0.70) - nd.gaussian_filter(x, 2.35)
    s = float(np.sqrt(np.mean(bp * bp))) + 1e-9
    return bp / s


def _prep_masked(I, G, valid):
    raw = np.asarray(I, float)
    g = np.asarray(G, float)
    x = raw - g
    v = valid.astype(float)
    vv = v > 0.5
    if int(vv.sum()) > 8:
        x = (x - float(np.median(x[vv]))) * v
    else:
        x = x * v
    n1 = nd.gaussian_filter(x, 0.70)
    d1 = nd.gaussian_filter(v, 0.70)
    n2 = nd.gaussian_filter(x, 2.20)
    d2 = nd.gaussian_filter(v, 2.20)
    bp = n1 / (d1 + 1e-3) - n2 / (d2 + 1e-3)
    bp = bp * v
    s = np.sqrt(max(float((bp * bp).sum()), 0.0) /
                (float(v.sum()) + 1e-9)) + 1e-9
    return bp / s


def _corr_w(a, b, wa, wb, R, exclude_center=False):
    swa = float(wa.sum())
    swb = float(wb.sum())
    if swa < 1e-8 or swb < 1e-8:
        return 0.0, 0.0, 0.0, True
    ma = float((a * wa).sum()) / swa
    mb = float((b * wb).sum()) / swb
    aa = (a - ma) * wa
    bb = (b - mb) * wb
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
    gj, gi = c0 - R + int(j), c0 - R + int(i)
    dx = _p3(C[gj, gi - 1], C[gj, gi], C[gj, gi + 1])
    dy = _p3(C[gj - 1, gi], C[gj, gi], C[gj + 1, gi])
    u = float(gi - c0) + dx
    v = float(gj - c0) + dy
    q = float(np.clip(float(S[j, i]) / np.sqrt(ea * eb), 0.0, 1.0))
    edge = (j <= 1 or j >= 2 * R - 1 or i <= 1 or i >= 2 * R - 1)
    return u, v, q, edge


def _grid_patches(a, b, ps, R):
    win = np.outer(np.hanning(ps), np.hanning(ps))
    base = (128 - ps) // 2
    pas, pbs, oxs, oys = [], [], [], []
    for oy in _OFFS:
        for ox in _OFFS:
            y0, x0 = base + oy, base + ox
            if y0 < 0 or x0 < 0 or y0 + ps > 128 or x0 + ps > 128:
                continue
            pas.append(a[y0:y0 + ps, x0:x0 + ps])
            pbs.append(b[y0:y0 + ps, x0:x0 + ps])
            oxs.append(ox)
            oys.append(oy)
    if not pas:
        z = np.zeros(0, float)
        return z, z, z, z, z
    pa = np.stack(pas, axis=0)
    pb = np.stack(pbs, axis=0)
    sw = float(win.sum()) + 1e-12
    ma = (pa * win).sum(axis=(1, 2)) / sw
    mb = (pb * win).sum(axis=(1, 2)) / sw
    aa = (pa - ma[:, None, None]) * win
    bb = (pb - mb[:, None, None]) * win
    ea = (aa * aa).sum(axis=(1, 2)) + 1e-12
    eb = (bb * bb).sum(axis=(1, 2)) + 1e-12
    FA = np.fft.fft2(aa, axes=(1, 2))
    FB = np.fft.fft2(bb, axes=(1, 2))
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(FA) * FB, axes=(1, 2)).real,
        axes=(1, 2)
    )
    c0 = ps // 2
    S = C[:, c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    xs, ys, us, vs, qs = [], [], [], [], []
    for k in range(len(pas)):
        Sk = S[k]
        j, i = np.unravel_index(np.argmax(Sk), Sk.shape)
        gj, gi = c0 - R + int(j), c0 - R + int(i)
        dx = _p3(C[k, gj, gi - 1], C[k, gj, gi], C[k, gj, gi + 1])
        dy = _p3(C[k, gj - 1, gi], C[k, gj, gi], C[k, gj + 1, gi])
        u = float(gi - c0) + dx
        v = float(gj - c0) + dy
        q = float(np.clip(float(Sk[j, i]) / np.sqrt(ea[k] * eb[k]), 0.0, 1.0))
        edge = (j <= 1 or j >= 2 * R - 1 or i <= 1 or i >= 2 * R - 1)
        if edge:
            q *= 0.35
        if not np.isfinite(u + v) or abs(u) > 10.5 or abs(v) > 10.5:
            continue
        xs.append(oxs[k] / 24.0)
        ys.append(oys[k] / 24.0)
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
    base = np.maximum(qs, 0.015) * np.exp(-r2n / (2.0 * 1.20 ** 2))
    w = base.copy()
    lams = np.array([1e-5, 1.5e-4, 1.5e-4, 4e-3, 4e-3, 4e-3], float)
    cu = cv = None
    good = base > 0.025
    for _ in range(5):
        sw = float(w.sum()) + 1e-12
        H = M.T @ (M * w[:, None]) + np.diag(lams * sw + 1e-10)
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
        ru = us - M @ cu
        rv = vs - M @ cv
        r = np.hypot(ru, rv)
        sc = max(1.4826 * float(np.median(r[good])), 0.12)
        w = base * np.minimum(1.0, 2.6 * sc / (r + 1e-9))
    return cu, cv


def _field(cu, cv):
    U = (cu[0] + cu[1] * _XN + cu[2] * _YN +
         cu[3] * _XN * _XN + cu[4] * _XN * _YN + cu[5] * _YN * _YN)
    V = (cv[0] + cv[1] * _XN + cv[2] * _YN +
         cv[3] * _XN * _XN + cv[4] * _XN * _YN + cv[5] * _YN * _YN)
    return np.clip(U, -11.5, 11.5), np.clip(V, -11.5, 11.5)


def _warp_field(bf, cu, cv):
    U, V = _field(cu, cv)
    return nd.map_coordinates(
        bf, [_YY + V, _XX + U], order=3, prefilter=False, mode='nearest'
    )


def _refine_one(a, va, b, vb, u, v, its=5):
    bf = nd.spline_filter(b, order=3, mode='nearest')
    ay, ax = np.gradient(a)
    for _ in range(its):
        yy = _YY + v
        xx = _XX + u
        bw = nd.map_coordinates(bf, [yy, xx], order=3,
                                prefilter=False, mode='nearest')
        vbw = nd.map_coordinates(vb, [yy, xx], order=1,
                                 prefilter=False, mode='constant', cval=0.0)
        by, bx = np.gradient(bw)
        gx = 0.5 * (ax + bx)
        gy = 0.5 * (ay + by)
        r = bw - a
        w0 = _WT * va * vbw
        sw = float(w0.sum())
        if sw < 10.0:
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


def _uniform_sym(a, va, b, vb, u0, v0):
    uf, vf = _refine_one(a, va, b, vb, u0, v0)
    ur, vr = _refine_one(b, vb, a, va, -u0, -v0)
    return 0.5 * (uf - ur), 0.5 * (vf - vr)


def _local_lk(a, bf, cu, cv):
    ay0, ax0 = np.gradient(a)
    xr = (_XX - _C) / 10.0
    yr = (_YY - _C) / 10.0
    for _ in range(3):
        bw = _warp_field(bf, cu, cv)
        gy0, gx0 = np.gradient(bw)
        gx = 0.5 * (ax0 + gx0)
        gy = 0.5 * (ay0 + gy0)
        r = bw - a
        rawE = gx * gx + gy * gy
        glob = float(rawE.sum()) + 1e-12
        w0 = np.exp(-_R2 / (2.0 * 20.0 ** 2))
        for sig in (8.0, 11.0, 15.0, 20.0):
            wt = np.exp(-_R2 / (2.0 * sig * sig))
            w0 = wt
            if float((wt * rawE).sum()) >= 0.008 * glob:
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


def _local_center_poly(a, bf, cu, cv):
    U, V = _field(cu, cv)
    bw = nd.map_coordinates(
        bf, [_YY + V, _XX + U], order=3, prefilter=False, mode='nearest'
    )
    ay, ax = np.gradient(a)
    by, bx = np.gradient(bw)
    gx = 0.5 * (ax + bx)
    gy = 0.5 * (ay + by)
    r = bw - a
    rawE = gx * gx + gy * gy
    glob = float(rawE.sum()) + 1e-12
    w0 = np.exp(-_R2 / (2.0 * 22.0 ** 2))
    for sig in (9.0, 12.0, 16.0, 22.0):
        wt = np.exp(-_R2 / (2.0 * sig * sig))
        w0 = wt
        if float((wt * rawE).sum()) >= 0.009 * glob:
            break
    sw = float(w0.sum()) + 1e-12
    sc = np.sqrt(float((w0 * r * r).sum()) / sw) + 1e-9
    rob = 1.0 / (1.0 + (r / (2.6 * sc)) ** 2)
    w = (w0 * rob).ravel()

    xr = (_XX - _C) / 10.0
    yr = (_YY - _C) / 10.0
    phi = [np.ones_like(_XX), xr, yr, xr * xr, xr * yr, yr * yr]
    J = np.empty((128, 128, 12), float)
    for k in range(6):
        J[..., k] = gx * phi[k]
        J[..., 6 + k] = gy * phi[k]
    Jf = J.reshape(-1, 12)
    H = Jf.T @ (Jf * w[:, None])
    rhs = Jf.T @ (w * r.ravel())
    tr = float(np.trace(H))
    if not np.isfinite(tr) or tr <= 1e-10:
        return 0.0, 0.0
    tt = tr / 12.0 + 1e-12
    lams = np.array([1e-5, 1e-2, 1e-2, 8e-2, 8e-2, 8e-2], float)
    for k in range(6):
        H[k, k] += tt * lams[k]
        H[6 + k, 6 + k] += tt * lams[k]
    try:
        dp = -np.linalg.solve(H, rhs)
    except np.linalg.LinAlgError:
        dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]
    if not np.all(np.isfinite(dp)):
        return 0.0, 0.0
    dp[0] = np.clip(dp[0], -0.6, 0.6)
    dp[6] = np.clip(dp[6], -0.6, 0.6)
    dp[[1, 2, 7, 8]] = np.clip(dp[[1, 2, 7, 8]], -0.4, 0.4)
    dp[[3, 4, 5, 9, 10, 11]] = np.clip(
        dp[[3, 4, 5, 9, 10, 11]], -0.25, 0.25
    )
    m2 = 8.25 / 100.0
    du = dp[0] + (dp[3] + dp[5]) * m2
    dv = dp[6] + (dp[9] + dp[11]) * m2
    return float(np.clip(du, -0.45, 0.45)), float(np.clip(dv, -0.45, 0.45))


def _single(a, b):
    u0, v0, q0, _ = _corr_w(a, b, _H128, _H128, 10)
    uc, vc, qc, _ = _corr_w(a, b, _WC, _WC, 10)
    if not np.isfinite(u0 + v0):
        u0, v0 = 0.0, 0.0
    if not np.isfinite(uc + vc):
        uc, vc = u0, v0
    xs, ys, us, vs, qs = _grid_patches(a, b, 40, 9)
    valid = np.isfinite(us + vs) & (qs > 0.035)
    nv = int(valid.sum())
    if nv < 6:
        if qc > 0.055:
            return uc, vc, 'uniform'
        return u0, v0, 'uniform'

    usv, vsv, qsv = us[valid], vs[valid], qs[valid]
    mu, mv = float(np.median(usv)), float(np.median(vsv))
    dev = np.hypot(usv - mu, vsv - mv)
    p75 = float(np.percentile(dev, 75.0))
    mshift = float(np.hypot(mu - u0, mv - v0))
    cshift = float(np.hypot(uc - u0, vc - v0))
    qmed = float(np.median(qsv))
    if qmed < 0.07:
        uniform = (p75 < 1.45 and mshift < 1.45 and cshift < 1.55)
    else:
        uniform = (p75 < 0.90 and mshift < 1.15 and cshift < 1.25)
    if uniform:
        return u0, v0, 'uniform'

    cu, cv = _fit_quad(xs, ys, us, vs, qs)
    if cu is None or abs(cu[0]) > 11.0 or abs(cv[0]) > 11.0:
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
            if dcu is not None:
                cu = cu + dcu
                cv = cv + dcv
                if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
                    return uc, vc, 'uniform'
                if abs(cu[0]) > 11.0 or abs(cv[0]) > 11.0:
                    return uc, vc, 'uniform'

    cu, cv = _local_lk(a, bf, cu.copy(), cv.copy())
    U, V = _field(cu, cv)
    if not (np.all(np.isfinite(U)) and np.all(np.isfinite(V))):
        return uc, vc, 'uniform'
    du, dv = _local_center_poly(a, bf, cu, cv)
    u = float(np.mean(U[59:69, 59:69])) + du
    v = float(np.mean(V[59:69, 59:69])) + dv
    if not np.isfinite(u + v) or np.hypot(u, v) > 11.0:
        return uc, vc, 'uniform'
    return u, v, 'flow'


def _masked_estimate(A, B, G):
    rawA = np.asarray(A, float)
    rawB = np.asarray(B, float)
    g = np.asarray(G, float)
    va0 = (rawA != g).astype(float)
    vb0 = (rawB != g).astype(float)

    sa = nd.gaussian_filter(va0, 0.65)
    sb = nd.gaussian_filter(vb0, 0.65)
    um, vm, qm, _ = _corr_w(sa, sb, _H128, _H128, 4, True)

    a = _prep_masked(rawA, g, va0)
    b = _prep_masked(rawB, g, vb0)
    ui, vi, qi, _ = _corr_w(
        a, b, _H128 * va0, _H128 * vb0, 4, True
    )

    rm = float(np.hypot(um, vm))
    ri = float(np.hypot(ui, vi))
    ok_m = (np.isfinite(rm) and 0.40 < rm < 3.4 and qm > 1e-4)
    ok_i = (np.isfinite(ri) and 0.40 < ri < 3.4 and qi > 0.015)

    if ok_m:
        u0, v0 = um, vm
    elif ok_i:
        u0, v0 = ui, vi
    else:
        u0, v0 = (um, vm) if np.isfinite(rm) else (0.0, 0.0)

    u, v = _uniform_sym(a, va0, b, vb0, u0, v0)
    bad = ((not np.isfinite(u + v)) or np.hypot(u - u0, v - v0) > 1.25
           or (ok_m and qi < 0.012))
    if bad:
        ones = np.ones((128, 128), float)
        us, vs = _uniform_sym(sa, ones, sb, ones, um, vm)
        if np.isfinite(us + vs) and np.hypot(us, vs) < 3.5:
            u, v = us, vs
        else:
            u, v = u0, v0
    if not np.isfinite(u + v):
        u, v = 0.0, 0.0
    return float(u), float(v)


def estimate(A, B, G):
    Af = np.asarray(A, float)
    Bf = np.asarray(B, float)
    Gf = np.asarray(G, float)
    fa = float((Af == Gf).mean())
    fb = float((Bf == Gf).mean())
    masked = (fa > 1e-3 or fb > 1e-3)

    if masked:
        u, v = _masked_estimate(Af, Bf, Gf)
    else:
        a = _prep_plain(Af, Gf)
        b = _prep_plain(Bf, Gf)
        u1, v1, mode = _single(a, b)
        if mode == 'uniform':
            ones = np.ones((128, 128), float)
            u, v = _uniform_sym(a, ones, b, ones, u1, v1)
        else:
            u, v = u1, v1

    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))
