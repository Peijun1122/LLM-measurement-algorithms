import numpy as np
from scipy import ndimage as nd

_C = 63.5
_YY, _XX = np.mgrid[:128, :128].astype(float)
_R2 = (_XX - _C) ** 2 + (_YY - _C) ** 2
_XN = (_XX - _C) / 24.0
_YN = (_YY - _C) / 24.0
_H128 = np.outer(np.hanning(128), np.hanning(128))
_WT = np.exp(-_R2 / (2.0 * 45.0 ** 2))
_WS = np.exp(-_R2 / (2.0 * 42.0 ** 2))
_WC = np.exp(-_R2 / (2.0 * 17.0 ** 2))
_OFFS = (-24, -12, 0, 12, 24)


def _leg(t, n):
    P = [np.ones_like(t)]
    if n >= 1:
        P.append(t.copy())
    for k in range(2, n + 1):
        P.append(((2 * k - 1) * t * P[-1] - (k - 1) * P[-2]) / k)
    return P


def _make_basis(nmax=4):
    xn = (_XX - _C) / 63.5
    yn = (_YY - _C) / 63.5
    px = _leg(xn, nmax)
    py = _leg(yn, nmax)
    phis = []
    degs = []
    for i in range(nmax + 1):
        for j in range(nmax + 1 - i):
            phis.append(px[i] * py[j])
            degs.append(i + j)
    phi = np.stack(phis, axis=-1)
    return phi, np.asarray(degs, float)


_PHI, _DEG = _make_basis(4)
_K = _PHI.shape[-1]
_PHI2 = _PHI.reshape(-1, _K)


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
    x = x - float(np.median(x))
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
        w = base * np.minimum(1.0, 2.6 * sc / (r + 1e-9))
    return cu, cv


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
        gyb, gxb = np.gradient(bw)
        gx = 0.5 * (ax + gxb)
        gy = 0.5 * (ay + gyb)
        r = bw - a
        prod = va * vbw
        w0 = _WT * prod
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


def _direct_fit(a, b, U, V):
    for sig, its in ((1.15, 2), (0.0, 3)):
        aa = nd.gaussian_filter(a, sig) if sig > 0 else a
        bb = nd.gaussian_filter(b, sig) if sig > 0 else b
        bf = nd.spline_filter(bb, order=3, mode='nearest')
        ay, ax = np.gradient(aa)
        for _ in range(its):
            yy = _YY + V
            xx = _XX + U
            bw = nd.map_coordinates(bf, [yy, xx], order=3,
                                    prefilter=False, mode='nearest')
            gyb, gxb = np.gradient(bw)
            gx = 0.5 * (ax + gxb)
            gy = 0.5 * (ay + gyb)
            r = bw - aa
            valid = ((xx > 1.0) & (xx < 126.0) &
                     (yy > 1.0) & (yy < 126.0))
            if int(valid.sum()) < 500:
                break
            av = np.abs(r[valid])
            sc = max(1.4826 * float(np.median(av)), 0.15)
            rob = 1.0 / (1.0 + (r / (2.6 * sc)) ** 2)
            w = _WS * valid * rob
            w_r = w.ravel()

            J = np.empty((128 * 128, 2 * _K), float)
            J[:, :_K] = gx.ravel()[:, None] * _PHI2
            J[:, _K:] = gy.ravel()[:, None] * _PHI2
            H = J.T @ (J * w_r[:, None])
            rhs = J.T @ (w_r * r.ravel())
            tr = float(np.trace(H)) / (2.0 * _K)
            if not np.isfinite(tr) or tr <= 1e-10:
                break
            reg = tr * (1.5e-4 + 8e-4 * (_DEG / 4.0) ** 2) + 1e-10
            idx = np.arange(_K)
            H[idx, idx] += reg
            H[idx + _K, idx + _K] += reg
            try:
                dc = np.linalg.solve(H, -rhs)
            except np.linalg.LinAlgError:
                dc = np.linalg.lstsq(H, -rhs, rcond=None)[0]
            if not np.all(np.isfinite(dc)):
                break
            dU = (_PHI2 @ dc[:_K]).reshape(128, 128)
            dV = (_PHI2 @ dc[_K:]).reshape(128, 128)
            mx = max(float(np.abs(dU).max()), float(np.abs(dV).max()))
            if mx > 2.5:
                dU *= 2.5 / mx
                dV *= 2.5 / mx
            U = np.clip(U + dU, -11.5, 11.5)
            V = np.clip(V + dV, -11.5, 11.5)
            cen = max(float(np.abs(dU[59:69, 59:69]).mean()),
                      float(np.abs(dV[59:69, 59:69]).mean()))
            if cen < 3e-4:
                break
    return U, V


def _local_affine(a, b, U, V):
    bf = nd.spline_filter(b, order=3, mode='nearest')
    ay0, ax0 = np.gradient(a)
    xr = (_XX - _C) / 10.0
    yr = (_YY - _C) / 10.0
    for _ in range(3):
        yy = _YY + V
        xx = _XX + U
        bw = nd.map_coordinates(bf, [yy, xx], order=3,
                                prefilter=False, mode='nearest')
        gyb, gxb = np.gradient(bw)
        gx = 0.5 * (ax0 + gxb)
        gy = 0.5 * (ay0 + gyb)
        r = bw - a
        rawE = gx * gx + gy * gy
        glob = float(rawE.sum()) + 1e-12
        wt = np.exp(-_R2 / (2.0 * 28.0 ** 2))
        for sig in (8.0, 11.0, 15.0, 20.0, 28.0):
            cand = np.exp(-_R2 / (2.0 * sig * sig))
            if float((cand * rawE).sum()) >= 0.007 * glob:
                wt = cand
                break
        sw = float(wt.sum()) + 1e-12
        sc = np.sqrt(float((wt * r * r).sum()) / sw) + 1e-9
        rob = 1.0 / (1.0 + (r / (2.6 * sc)) ** 2)
        w = (wt * rob).ravel()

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
        dU = dp[0] + dp[1] * xr + dp[2] * yr
        dV = dp[3] + dp[4] * xr + dp[5] * yr
        U = np.clip(U + dU, -11.5, 11.5)
        V = np.clip(V + dV, -11.5, 11.5)
        if abs(dp[0]) + abs(dp[3]) < 5e-4:
            break
    return U, V


def _single(a, b):
    u0, v0, q0, _ = _corr(a, b, _H128, 10)
    uc, vc, qc, _ = _corr(a, b, _WC, 10)
    xs, ys, us, vs, qs = _grid_patches(a, b, 40, 9)
    valid = qs > 0.07
    if int(valid.sum()) < 7:
        if qc > 0.08:
            return uc, vc, False
        return u0, v0, False

    usv, vsv = us[valid], vs[valid]
    mu, mv = float(np.median(usv)), float(np.median(vsv))
    dev = np.hypot(usv - mu, vsv - mv)
    p75 = float(np.percentile(dev, 75.0))
    mshift = float(np.hypot(mu - u0, mv - v0))
    cshift = float(np.hypot(uc - u0, vc - v0))
    if p75 < 0.95 and mshift < 1.15 and cshift < 1.20:
        return u0, v0, False

    cu, cv = _fit_quad(xs, ys, us, vs, qs)
    if (cu is None or cv is None or
            abs(cu[0]) > 11.0 or abs(cv[0]) > 11.0):
        return uc, vc, False

    U = (cu[0] + cu[1] * _XN + cu[2] * _YN +
         cu[3] * _XN * _XN + cu[4] * _XN * _YN + cu[5] * _YN * _YN)
    V = (cv[0] + cv[1] * _XN + cv[2] * _YN +
         cv[3] * _XN * _XN + cv[4] * _XN * _YN + cv[5] * _YN * _YN)
    if not (np.all(np.isfinite(U)) and np.all(np.isfinite(V))):
        return uc, vc, False

    U, V = _direct_fit(a, b, np.clip(U, -11.5, 11.5),
                       np.clip(V, -11.5, 11.5))
    U, V = _local_affine(a, b, U, V)
    u = float(np.mean(U[59:69, 59:69]))
    v = float(np.mean(V[59:69, 59:69]))
    if not (np.isfinite(u + v)) or np.hypot(u, v) > 11.0:
        return uc, vc, False
    return u, v, True


def _masked_estimate(A, B, G, eqA, eqB):
    pa = eqA.astype(float)
    pb = eqB.astype(float)
    if pa.mean() > 0.5:
        pa = 1.0 - pa
    if pb.mean() > 0.5:
        pb = 1.0 - pb
    pas = nd.gaussian_filter(pa, 0.8)
    pbs = nd.gaussian_filter(pb, 0.8)
    um, vm, qm, _ = _corr(pas, pbs, _H128, 4, exclude_center=True)

    a, va = _prep_masked(A, G)
    b, vb = _prep_masked(B, G)
    ui, vi, qi, _ = _corr(a, b, _H128, 4, exclude_center=True)

    mm = float(np.hypot(um, vm))
    mi = float(np.hypot(ui, vi))
    ok_m = np.isfinite(mm) and 0.35 < mm < 3.8 and qm > 0.004
    ok_i = (np.isfinite(mi) and qi > 0.03 and 0.35 < mi < 3.8)

    if ok_m:
        u0, v0 = um, vm
        if ok_i and qi > 0.12 and np.hypot(ui - um, vi - vm) > 1.5:
            u0, v0 = ui, vi
    elif ok_i:
        u0, v0 = ui, vi
    else:
        u0, v0 = (um, vm) if np.isfinite(mm) else (0.0, 0.0)

    u, v = _uniform_sym(a, va, b, vb, u0, v0)
    if not (np.isfinite(u + v)):
        u, v = u0, v0
    if ok_m and np.hypot(u - um, v - vm) > 1.3 and qi < 0.15:
        u, v = um, vm
    return float(u), float(v)


def estimate(A, B, G):
    Af = np.asarray(A, float)
    Bf = np.asarray(B, float)
    Gf = np.asarray(G, float)
    eqA = (Af == Gf)
    eqB = (Bf == Gf)
    fa = float(eqA.mean())
    fb = float(eqB.mean())
    masked = ((fa > 2e-4 and fb > 2e-4) or fa > 0.02 or fb > 0.02)

    if masked:
        u, v = _masked_estimate(Af, Bf, Gf, eqA, eqB)
    else:
        a = _prep(Af, Gf)
        b = _prep(Bf, Gf)
        u1, v1, flow = _single(a, b)
        if flow:
            u, v = u1, v1
        else:
            ones = np.ones((128, 128), float)
            u, v = _uniform_sym(a, ones, b, ones, u1, v1)

    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))
