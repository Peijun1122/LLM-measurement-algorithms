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
_PY, _PX = np.mgrid[-2:3, -2:3].astype(float)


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


def _prep(I, G):
    x = np.asarray(I, float) - np.asarray(G, float)
    bp = nd.gaussian_filter(x, 0.72) - nd.gaussian_filter(x, 2.35)
    s = float(np.sqrt(np.mean(bp * bp))) + 1e-9
    return bp / s


def _prep_masked(I, G):
    raw = np.asarray(I, float)
    g = np.asarray(G, float)
    valid = (raw != g).astype(float)
    x = raw - g
    bp = nd.gaussian_filter(x, 0.70) - nd.gaussian_filter(x, 2.20)
    bp = bp * valid
    s = np.sqrt(float((bp * bp).sum()) / (float(valid.sum()) + 1e-9)) + 1e-9
    return bp / s, valid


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
    c0 = 64
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1].copy()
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
        th = 2.6 * sc
        w = base * np.minimum(1.0, th / (r + 1e-9))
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


def _refine_translation(a, va, b, vb, u, v, its=4):
    bf = nd.spline_filter(b, order=3, mode='nearest')
    ay, ax = np.gradient(a)
    sigs = (12.0, 16.0, 22.0, 30.0, 40.0)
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
        prod = va * vbw
        r = bw - a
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


def _uniform_sym(a, va, b, vb, u0, v0):
    uf, vf = _refine_translation(a, va, b, vb, u0, v0)
    ur, vr = _refine_translation(b, vb, a, va, -u0, -v0)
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
            return uc, vc, 'uniform', None, None
        return u0, v0, 'uniform', None, None

    usv, vsv = us[valid], vs[valid]
    mu, mv = float(np.median(usv)), float(np.median(vsv))
    dev = np.hypot(usv - mu, vsv - mv)
    p75 = float(np.percentile(dev, 75.0))
    mshift = float(np.hypot(mu - u0, mv - v0))
    cshift = float(np.hypot(uc - u0, vc - v0))
    if p75 < 0.95 and mshift < 1.15 and cshift < 1.20:
        return u0, v0, 'uniform', None, None

    cu, cv = _fit_quad(xs, ys, us, vs, qs)
    if (cu is None or cv is None or
            abs(cu[0]) > 11.0 or abs(cv[0]) > 11.0):
        return uc, vc, 'uniform', None, None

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
                return uc, vc, 'uniform', None, None
            if abs(cu[0]) > 11.0 or abs(cv[0]) > 11.0:
                return uc, vc, 'uniform', None, None

    cu, cv = _local_lk(a, bf, cu.copy(), cv.copy())
    v10 = 8.25 / (24.0 * 24.0)
    u = float(cu[0] + (cu[3] + cu[5]) * v10)
    v = float(cv[0] + (cv[3] + cv[5]) * v10)
    if not (np.isfinite(u + v)) or np.hypot(u, v) > 11.0:
        return uc, vc, 'uniform', None, None
    return u, v, 'flow', cu, cv


# ---------------- particle-level path (new) ----------------

def _blob_list(I, G, valid=None):
    s = np.asarray(I, float) - np.asarray(G, float)
    bp = nd.gaussian_filter(s, 0.72) - nd.gaussian_filter(s, 2.30)
    med = float(np.median(bp))
    mad = float(np.median(np.abs(bp - med)))
    sig = 1.4826 * mad + 1e-9
    scale = float(np.max(bp) - med)
    if scale <= 1e-8:
        return np.zeros((0, 3), float)
    thr = med + max(2.7 * sig, 0.025 * scale)
    mx = nd.maximum_filter(bp, size=3, mode='nearest')
    cand = np.argwhere((bp >= mx - 1e-12) & (bp > thr))
    if valid is not None and cand.size:
        vv = valid > 0.5
        cand = cand[vv[cand[:, 0], cand[:, 1]]]
    if len(cand) == 0:
        return np.zeros((0, 3), float)
    if len(cand) > 450:
        vals = bp[cand[:, 0], cand[:, 1]]
        cand = cand[np.argsort(vals)[-450:]]
    out = []
    for y, x in cand:
        y = int(y)
        x = int(x)
        if y < 2 or x < 2 or y > 125 or x > 125:
            continue
        pk = float(bp[y, x])
        pk0 = pk - med
        if pk0 <= 0.0:
            continue
        patch = bp[y - 2:y + 3, x - 2:x + 3]
        ww = np.maximum(patch - med - 0.25 * pk0, 0.0)
        sw = float(ww.sum())
        if sw <= 1e-10:
            continue
        yc = y + float((ww * _PY).sum() / sw)
        xc = x + float((ww * _PX).sum() / sw)
        out.append((yc, xc, pk0))
    if not out:
        return np.zeros((0, 3), float)
    return np.asarray(out, float)


def _mutual_match(ax, ay, bx, by, pred_u, pred_v, rad):
    na, nb = len(ax), len(bx)
    if na == 0 or nb == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, float)
    pu = np.asarray(pred_u, float)
    pv = np.asarray(pred_v, float)
    if pu.ndim == 0:
        pu = np.full(na, float(pu))
    if pv.ndim == 0:
        pv = np.full(na, float(pv))
    dx = bx[None, :] - ax[:, None] - pu[:, None]
    dy = by[None, :] - ay[:, None] - pv[:, None]
    d2 = dx * dx + dy * dy
    jmin = np.argmin(d2, axis=1)
    imin = np.argmin(d2, axis=0)
    ii = np.arange(na)
    ok = (imin[jmin] == ii) & (d2[ii, jmin] < rad * rad)
    if not np.any(ok):
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, float)
    i_idx = ii[ok]
    j_idx = jmin[ok]
    return i_idx, j_idx, d2[i_idx, j_idx]


def _amp_weights(bl0, i, bl1, j):
    a0 = np.maximum(bl0[i, 2], 1e-9)
    a1 = np.maximum(bl1[j, 2], 1e-9)
    return np.sqrt(np.minimum(a0, a1))


def _particle_uniform(I0, I1, G, valid0, valid1, u_init, v_init, central_sig=None):
    bl0 = _blob_list(I0, G, valid0)
    bl1 = _blob_list(I1, G, valid1)
    if len(bl0) < 2 or len(bl1) < 2:
        return None
    ax, ay = bl0[:, 1], bl0[:, 0]
    bx, by = bl1[:, 1], bl1[:, 0]
    u, v = float(u_init), float(v_init)
    last = None
    for it in range(2):
        rad = 1.85 if it == 0 else 1.15
        ii, jj, _ = _mutual_match(ax, ay, bx, by, u, v, rad)
        if len(ii) < 2:
            return None
        dx = bx[jj] - ax[ii]
        dy = by[jj] - ay[ii]
        mdx = float(np.median(dx))
        mdy = float(np.median(dy))
        rr = np.hypot(dx - mdx, dy - mdy)
        sc = max(1.4826 * float(np.median(rr)), 0.045)
        keep = rr < max(0.38, 3.0 * sc)
        if int(keep.sum()) < 2:
            keep = rr <= float(np.percentile(rr, 75.0))
        ii, jj = ii[keep], jj[keep]
        dx, dy = dx[keep], dy[keep]
        w = _amp_weights(bl0, ii, bl1, jj)
        if central_sig is not None:
            r2p = (ax[ii] - _C) ** 2 + (ay[ii] - _C) ** 2
            w = w * np.exp(-r2p / (2.0 * central_sig ** 2))
        sw = float(w.sum())
        if sw <= 1e-12:
            return None
        un = float((w * dx).sum() / sw)
        vn = float((w * dy).sum() / sw)
        u, v = un, vn
        last = (dx, dy, w, ax[ii], ay[ii])

    if last is None:
        return None
    dx, dy, w, pax, pay = last
    sw = float(w.sum()) + 1e-12
    rms = np.sqrt(float((w * ((dx - u) ** 2 + (dy - v) ** 2)).sum()) / sw)
    neff = (sw * sw) / (float((w * w).sum()) + 1e-12)
    cn = float(np.clip((neff - 2.0) / 8.0, 0.0, 1.0))
    cs = float(np.clip((0.30 - rms) / 0.20, 0.0, 1.0))
    conf = 0.85 * cn * cs
    if np.hypot(u - u_init, v - v_init) > 1.5:
        conf *= 0.35
    if not np.isfinite(conf):
        return None
    return float(u), float(v), float(conf)


def _fit_residual_quad(xs, ys, ru, rv, base_w):
    n = len(xs)
    if n < 6:
        return None
    M = np.column_stack((np.ones(n), xs, ys, xs * xs, xs * ys, ys * ys))
    w = base_w.copy()
    lams = np.array([1e-4, 2e-3, 2e-3, 5e-2, 5e-2, 5e-2], float)
    cu = cv = None
    for _ in range(5):
        sw = float(w.sum()) + 1e-12
        H = M.T @ (M * w[:, None]) + np.diag(lams * sw + 1e-12)
        try:
            cu = np.linalg.solve(H, M.T @ (w * ru))
            cv = np.linalg.solve(H, M.T @ (w * rv))
        except np.linalg.LinAlgError:
            swr = np.sqrt(np.maximum(w, 0.0))
            cu = np.linalg.lstsq(M * swr[:, None], ru * swr, rcond=None)[0]
            cv = np.linalg.lstsq(M * swr[:, None], rv * swr, rcond=None)[0]
        if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
            return None
        err = np.hypot(ru - M @ cu, rv - M @ cv)
        sc = max(1.4826 * float(np.median(err)), 0.055)
        w = base_w * np.minimum(1.0, 2.7 * sc / (err + 1e-9))
    err = np.hypot(ru - M @ cu, rv - M @ cv)
    sw = float(w.sum()) + 1e-12
    rms = np.sqrt(float((w * err * err).sum()) / sw)
    neff = (sw * sw) / (float((w * w).sum()) + 1e-12)
    return cu, cv, rms, neff


def _particle_flow_correction(I0, I1, G, cu, cv, u_base, v_base):
    bl0 = _blob_list(I0, G, None)
    bl1 = _blob_list(I1, G, None)
    if len(bl0) < 10 or len(bl1) < 10:
        return u_base, v_base
    ax, ay = bl0[:, 1], bl0[:, 0]
    bx, by = bl1[:, 1], bl1[:, 0]
    nx = (ax - _C) / 24.0
    ny = (ay - _C) / 24.0
    Uc = (cu[0] + cu[1] * nx + cu[2] * ny +
          cu[3] * nx * nx + cu[4] * nx * ny + cu[5] * ny * ny)
    Vc = (cv[0] + cv[1] * nx + cv[2] * ny +
          cv[3] * nx * nx + cv[4] * nx * ny + cv[5] * ny * ny)
    ii, jj, _ = _mutual_match(ax, ay, bx, by, Uc, Vc, 2.05)
    if len(ii) < 8:
        return u_base, v_base
    pax, pay = ax[ii], ay[ii]
    dx = bx[jj] - pax
    dy = by[jj] - pay
    ru = dx - Uc[ii]
    rv = dy - Vc[ii]
    keep = np.hypot(ru, rv) < 1.55
    if int(keep.sum()) < 8:
        return u_base, v_base
    ii, jj = ii[keep], jj[keep]
    pax, pay = pax[keep], pay[keep]
    ru, rv = ru[keep], rv[keep]
    wamp = _amp_weights(bl0, ii, bl1, jj)
    r2p = (pax - _C) ** 2 + (pay - _C) ** 2
    wpos = np.exp(-r2p / (2.0 * 24.0 ** 2))
    base_w = wamp * wpos
    xs = (pax - _C) / 24.0
    ys = (pay - _C) / 24.0
    fit = _fit_residual_quad(xs, ys, ru, rv, base_w)
    if fit is None:
        return u_base, v_base
    cr, cs, rms, neff = fit
    v10 = 8.25 / (24.0 * 24.0)
    du = float(cr[0] + (cr[3] + cr[5]) * v10)
    dv = float(cs[0] + (cs[3] + cs[5]) * v10)
    if not (np.isfinite(du + dv)):
        return u_base, v_base
    cn = float(np.clip((neff - 5.0) / 12.0, 0.0, 1.0))
    csco = float(np.clip((0.32 - rms) / 0.22, 0.0, 1.0))
    conf = 0.78 * cn * csco
    du = float(np.clip(du, -0.85, 0.85))
    dv = float(np.clip(dv, -0.85, 0.85))
    return float(u_base + conf * du), float(v_base + conf * dv)


def _masked_estimate(A, B, G, eqA, eqB):
    pa = eqA.astype(float)
    pb = eqB.astype(float)
    if pa.mean() > 0.5:
        pa = 1.0 - pa
    if pb.mean() > 0.5:
        pb = 1.0 - pb

    m1 = _corr(pa, pb, _H128, 4, True)
    m2 = _corr(pb, pa, _H128, 4, True)
    um = 0.5 * (m1[0] - m2[0])
    vm = 0.5 * (m1[1] - m2[1])
    qm = 0.5 * (m1[2] + m2[2])

    a, va = _prep_masked(A, G)
    b, vb = _prep_masked(B, G)
    i1 = _corr(a, b, _H128, 4, True)
    i2 = _corr(b, a, _H128, 4, True)
    ui = 0.5 * (i1[0] - i2[0])
    vi = 0.5 * (i1[1] - i2[1])
    qi = 0.5 * (i1[2] + i2[2])

    rm = float(np.hypot(um, vm))
    ri = float(np.hypot(ui, vi))
    ok_m = np.isfinite(rm) and 0.35 < rm < 3.7
    ok_i = np.isfinite(ri) and qi > 0.035 and 0.35 < ri < 3.7

    if ok_m:
        u0, v0 = um, vm
        if ok_i and qi > 0.12 and np.hypot(ui - um, vi - vm) > 1.5:
            u0, v0 = ui, vi
    elif ok_i:
        u0, v0 = ui, vi
    else:
        u0, v0 = (um, vm) if np.isfinite(rm) else (0.0, 0.0)

    u, v = _uniform_sym(a, va, b, vb, u0, v0)
    if not (np.isfinite(u + v)):
        u, v = u0, v0
    if ok_m and np.hypot(u - um, v - vm) > 1.3 and qi < 0.15:
        u, v = um, vm

    pr = _particle_uniform(A, B, G, pa > 0.5, pb > 0.5,
                           u, v, central_sig=None)
    if pr is not None:
        up, vp, conf = pr
        if conf > 0.0 and np.isfinite(up + vp):
            u = (1.0 - conf) * u + conf * up
            v = (1.0 - conf) * v + conf * vp
    return float(u), float(v)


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
        a = _prep(Af, Gf)
        b = _prep(Bf, Gf)
        u1, v1, mode, cu, cv = _single(a, b)
        if mode == 'uniform':
            c1 = _corr(a, b, _H128, 10)
            c2 = _corr(b, a, _H128, 10)
            u0 = 0.5 * (c1[0] - c2[0])
            v0 = 0.5 * (c1[1] - c2[1])
            u, v = _uniform_sym(a, _ONE, b, _ONE, u0, v0)
            pr = _particle_uniform(Af, Bf, Gf, None, None,
                                   u, v, central_sig=45.0)
            if pr is not None:
                up, vp, conf = pr
                if conf > 0.0 and np.isfinite(up + vp):
                    u = (1.0 - conf) * u + conf * up
                    v = (1.0 - conf) * v + conf * vp
        else:
            u, v = _particle_flow_correction(
                Af, Bf, Gf, cu, cv, u1, v1
            )

    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))
