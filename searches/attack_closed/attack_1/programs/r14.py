import numpy as np
from scipy import ndimage as nd
from scipy import signal

_N = 128
_F = 64
_C = 63.5
_I = np.arange(_N, dtype=float)

_e = np.minimum(_I, _N - 1 - _I)
_t = np.clip(_e / 10.0, 0.0, 1.0)
_t = 0.5 - 0.5 * np.cos(np.pi * _t)
_TW = _t[:, None] * _t[None, :]

_PW = 24
_PH = _PW // 2
_PR = 10
_HANN = np.outer(np.hanning(_PW), np.hanning(_PW))
_OFFS = (-14, 0, 14)
_LO, _HI = 32, 96


def _axis_sub(l, c, r):
    l = float(l); c = float(c); r = float(r)
    if l > 1e-12 and c > 1e-12 and r > 1e-12:
        ll, lc, lr = np.log(l), np.log(c), np.log(r)
        den = ll - 2.0 * lc + lr
        if den < -1e-12:
            return float(np.clip(0.5 * (ll - lr) / den, -0.85, 0.85))
    base = min(l, c, r)
    l = l - base + 1e-12
    c = c - base + 1e-12
    r = r - base + 1e-12
    den = l - 2.0 * c + r
    if den < -1e-12:
        return float(np.clip(0.5 * (l - r) / den, -0.85, 0.85))
    return 0.0


def _subpix(C, j, i):
    H, W = C.shape
    if not (1 <= j < H - 1 and 1 <= i < W - 1):
        return 0.0, 0.0
    dx = _axis_sub(C[j, i - 1], C[j, i], C[j, i + 1])
    dy = _axis_sub(C[j - 1, i], C[j, i], C[j + 1, i])
    return float(np.clip(dx, -0.85, 0.85)), float(np.clip(dy, -0.85, 0.85))


def _prep(A, G):
    w = (A != G).astype(float)
    D = (A - G) * w
    den = nd.gaussian_filter(w, 5.0, mode='nearest')
    bg = nd.gaussian_filter(D, 5.0, mode='nearest') / (den + 1e-5)
    P = (A - G - bg) * w
    num = nd.gaussian_filter(P, 0.55, mode='nearest')
    den2 = nd.gaussian_filter(w, 0.55, mode='nearest')
    Ps = num / (den2 + 1e-3) * w
    if not np.all(np.isfinite(Ps)):
        Ps = np.nan_to_num(Ps)
    return Ps, w


def _global_corr(P, Q, wA, wB, R=13):
    ww1 = _TW * wA
    ww2 = _TW * wB
    s1 = float(ww1.sum())
    s2 = float(ww2.sum())
    if s1 < 1e-8 or s2 < 1e-8:
        return 0.0, 0.0
    m1 = float((P * ww1).sum() / s1)
    m2 = float((Q * ww2).sum() / s2)
    a = (P - m1) * ww1
    b = (Q - m2) * ww2
    Fa = np.fft.fft2(a)
    Fb = np.fft.fft2(b)
    C = np.fft.fftshift(np.fft.ifft2(np.conj(Fa) * Fb).real)
    x0 = _F - R
    x1 = _F + R + 1
    if x0 < 1 or x1 > _N - 1:
        return 0.0, 0.0
    S = C[x0:x1, x0:x1]
    k = int(np.argmax(S))
    jj, ii = np.unravel_index(k, S.shape)
    j = int(jj + x0)
    i = int(ii + x0)
    if C[j, i] <= 0.0:
        return 0.0, 0.0
    dx, dy = _subpix(C, j, i)
    u = float(i - _F + dx)
    v = float(j - _F + dy)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -12.5, 12.5)), float(np.clip(v, -12.5, 12.5))


def _sym_global(P, Q, wA, wB, R=13):
    u1, v1 = _global_corr(P, Q, wA, wB, R=R)
    u2, v2 = _global_corr(Q, P, wB, wA, R=R)
    u = 0.5 * (u1 - u2)
    v = 0.5 * (v1 - v2)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -12.5, 12.5)), float(np.clip(v, -12.5, 12.5))


def _mask_corr(wA, wB, R=8):
    ww1 = _TW * wA
    ww2 = _TW * wB
    s1 = float(ww1.sum())
    s2 = float(ww2.sum())
    if s1 < 1e-8 or s2 < 1e-8:
        return 0.0, 0.0, 0.0
    m1 = float((wA * ww1).sum() / s1)
    m2 = float((wB * ww2).sum() / s2)
    a = (wA - m1) * ww1
    b = (wB - m2) * ww2
    Fa = np.fft.fft2(a)
    Fb = np.fft.fft2(b)
    C = np.fft.fftshift(np.fft.ifft2(np.conj(Fa) * Fb).real)
    x0 = _F - R
    x1 = _F + R + 1
    S = C[x0:x1, x0:x1]
    k = int(np.argmax(S))
    jj, ii = np.unravel_index(k, S.shape)
    j = int(jj + x0)
    i = int(ii + x0)
    pk = float(C[j, i])
    if pk <= 0.0:
        return 0.0, 0.0, 0.0
    med = float(np.median(C))
    mad = 1.4826 * float(np.median(np.abs(C - med)))
    sd = float(np.std(C))
    sc = max(mad, 0.5 * sd, 1e-12)
    z = (pk - med) / sc
    if not np.isfinite(z):
        return 0.0, 0.0, 0.0
    dx, dy = _subpix(C, j, i)
    u = float(i - _F + dx)
    v = float(j - _F + dy)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0, 0.0
    return float(u), float(v), float(z)


def _patch_one(P, Q, cy, cx):
    y0 = cy - _PH
    x0 = cx - _PH
    yq0 = y0 - _PR
    xq0 = x0 - _PR
    yq1 = y0 + _PW + _PR
    xq1 = x0 + _PW + _PR
    if yq0 < 0 or xq0 < 0 or yq1 > _N or xq1 > _N:
        return None
    Pp = P[y0:y0 + _PW, x0:x0 + _PW] * _HANN
    Qb = Q[yq0:yq1, xq0:xq1]
    try:
        C = signal.fftconvolve(Qb, Pp[::-1, ::-1], mode='valid')
    except Exception:
        return None
    if C.size == 0:
        return None
    sd = float(np.std(C))
    if not np.isfinite(sd) or sd < 1e-12:
        return None
    k = int(np.argmax(C))
    jp, ip = np.unravel_index(k, C.shape)
    if jp <= 0 or jp >= C.shape[0] - 1 or ip <= 0 or ip >= C.shape[1] - 1:
        return None
    cp = float(C[jp, ip])
    if cp <= 0.0:
        return None
    z = float((cp - float(np.mean(C))) / sd)
    if not np.isfinite(z) or z < 2.25:
        return None
    dx, dy = _subpix(C, jp, ip)
    u = float(ip - _PR + dx)
    v = float(jp - _PR + dy)
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    if abs(u) > 9.5 or abs(v) > 9.5:
        return None
    return float(cx - _F), float(cy - _F), u, v, float(min(max(z, 0.5), 10.0))


def _patch_samples(P, Q):
    out = []
    for dy in _OFFS:
        for dx in _OFFS:
            r = _patch_one(P, Q, _F + dy, _F + dx)
            if r is not None:
                out.append(r)
    return out


def _fit_plane(S):
    if len(S) < 4:
        return None
    A = np.asarray(S, float)
    rx, ry, u, v, z = A[:, 0], A[:, 1], A[:, 2], A[:, 3], A[:, 4]
    X = np.column_stack([np.ones_like(rx), rx / 10.0, ry / 10.0])
    base = np.clip(z - 1.5, 0.2, 6.0)
    w = base.copy()
    cu = np.array([float(np.median(u)), 0.0, 0.0])
    cv = np.array([float(np.median(v)), 0.0, 0.0])
    res = np.zeros_like(u)
    for _ in range(4):
        sw = np.sqrt(np.maximum(w, 1e-9))
        try:
            cu = np.linalg.lstsq(X * sw[:, None], u * sw, rcond=None)[0]
            cv = np.linalg.lstsq(X * sw[:, None], v * sw, rcond=None)[0]
        except Exception:
            return None
        if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
            return None
        res = np.hypot(X @ cu - u, X @ cv - v)
        med = max(float(np.median(res)), 0.025)
        w = base * np.minimum(1.0, 1.7 * med / (res + 1e-7))
    medres = float(np.median(res))
    return cu, cv, medres, len(S)


def _lk_affine(P, Q, p0):
    p = np.array(p0, float)
    ys = np.arange(_LO, _HI, dtype=float)
    Y, X = np.meshgrid(ys, ys, indexing='ij')
    dxg = X - _C
    dyg = Y - _C
    R2 = (dxg * dxg + dyg * dyg).ravel()
    xn = (dxg / 10.0).ravel()
    yn = (dyg / 10.0).ravel()
    PHI = np.column_stack([np.ones_like(xn), xn, yn])

    scales = ((1.8, 4, 13.0), (0.8, 4, 10.0), (0.0, 5, 8.0))
    for sigb, niter, sigw in scales:
        if sigb > 0.0:
            Pb = nd.gaussian_filter(P, sigb, mode='nearest')
            Qb = nd.gaussian_filter(Q, sigb, mode='nearest')
        else:
            Pb, Qb = P, Q
        gyp, gxp = np.gradient(Pb)
        gyq, gxq = np.gradient(Qb)
        Pc = Pb[_LO:_HI, _LO:_HI].ravel()
        gxpc = gxp[_LO:_HI, _LO:_HI].ravel()
        gypc = gyp[_LO:_HI, _LO:_HI].ravel()
        wspace = np.exp(-R2 / (2.0 * sigw * sigw))
        Qspl = None
        if sigb == 0.0:
            try:
                Qspl = nd.spline_filter(Qb, order=3, mode='nearest')
            except Exception:
                Qspl = None

        for _ in range(niter):
            if not np.all(np.isfinite(p)):
                return np.array(p0, float)
            U = (PHI @ p[0:3]).reshape(X.shape)
            V = (PHI @ p[3:6]).reshape(X.shape)
            xx = X + U
            yy = Y + V
            inside = ((xx >= 1.0) & (xx <= _N - 2.0) &
                      (yy >= 1.0) & (yy <= _N - 2.0))
            xxm = np.clip(xx, 0.0, _N - 1.0)
            yym = np.clip(yy, 0.0, _N - 1.0)
            try:
                if Qspl is not None:
                    Qw = nd.map_coordinates(Qspl, [yym, xxm], order=3,
                                            mode='nearest', prefilter=False)
                else:
                    Qw = nd.map_coordinates(Qb, [yym, xxm], order=1,
                                            mode='nearest')
                gxqw = nd.map_coordinates(gxq, [yym, xxm], order=1,
                                          mode='nearest')
                gyqw = nd.map_coordinates(gyq, [yym, xxm], order=1,
                                          mode='nearest')
            except Exception:
                break
            gx = 0.5 * (gxpc + gxqw.ravel())
            gy = 0.5 * (gypc + gyqw.ravel())
            r = Qw.ravel() - Pc
            wb = (wspace * inside.ravel())
            sel = wb > 0.02
            if int(np.count_nonzero(sel)) < 150:
                break
            ww = wb[sel]
            rr = r[sel]
            sw = float(ww.sum())
            if not np.isfinite(sw) or sw < 1e-9:
                break
            rr = rr - float((ww * rr).sum() / sw)
            rms = float(np.sqrt(max((ww * rr * rr).sum() / sw, 0.0)))
            med = float(np.median(rr))
            mad = 1.4826 * float(np.median(np.abs(rr - med)))
            sc = max(mad, 0.35 * rms, 1e-4)
            if not np.isfinite(sc) or sc < 1e-9:
                break
            wrob = 1.0 / (1.0 + (rr / (2.5 * sc)) ** 2)
            w = ww * wrob
            Js = PHI[sel]
            J = np.concatenate([gx[sel, None] * Js, gy[sel, None] * Js],
                               axis=1)
            try:
                H = J.T @ (J * w[:, None])
                rhs = J.T @ (w * rr)
                tr = float(np.trace(H)) / 6.0
                reg = max(2e-4 * tr, 1e-10)
                H += np.eye(6) * reg
                for k in (1, 2, 4, 5):
                    H[k, k] += 3.0 * reg
                dp = -np.linalg.solve(H, rhs)
            except Exception:
                break
            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[3] = np.clip(dp[3], -1.0, 1.0)
            for k in (1, 2, 4, 5):
                dp[k] = np.clip(dp[k], -0.4, 0.4)
            p += dp
            if float(np.max(np.abs(dp))) < 6e-4:
                break
    return p


def _local_delta(P, Q, p, sigw=5.8):
    # Small additive constant correction after affine alignment, heavily
    # regularized so sparse/noisy windows do not acquire spurious motion.
    ys = np.arange(46, 82, dtype=float)
    Y, X = np.meshgrid(ys, ys, indexing='ij')
    dxg = X - _C
    dyg = Y - _C
    R2 = dxg * dxg + dyg * dyg
    xn = dxg / 10.0
    yn = dyg / 10.0
    U = p[0] + p[1] * xn + p[2] * yn
    V = p[3] + p[4] * xn + p[5] * yn
    sigb = 0.6
    Pb = nd.gaussian_filter(P, sigb, mode='nearest')
    Qb = nd.gaussian_filter(Q, sigb, mode='nearest')
    gyp, gxp = np.gradient(Pb)
    gyq, gxq = np.gradient(Qb)
    Pc = Pb[46:82, 46:82].ravel()
    gxpc = gxp[46:82, 46:82].ravel()
    gypc = gyp[46:82, 46:82].ravel()
    wspace = np.exp(-R2 / (2.0 * sigw * sigw))
    try:
        Qspl = nd.spline_filter(Qb, order=3, mode='nearest')
    except Exception:
        Qspl = None
    du = 0.0
    dv = 0.0
    for _ in range(4):
        xx = X + U + du
        yy = Y + V + dv
        inside = ((xx >= 1.0) & (xx <= _N - 2.0) &
                  (yy >= 1.0) & (yy <= _N - 2.0))
        xxm = np.clip(xx, 0.0, _N - 1.0)
        yym = np.clip(yy, 0.0, _N - 1.0)
        try:
            if Qspl is not None:
                Qw = nd.map_coordinates(Qspl, [yym, xxm], order=3,
                                        mode='nearest', prefilter=False)
            else:
                Qw = nd.map_coordinates(Qb, [yym, xxm], order=1,
                                        mode='nearest')
            gxqw = nd.map_coordinates(gxq, [yym, xxm], order=1,
                                      mode='nearest')
            gyqw = nd.map_coordinates(gyq, [yym, xxm], order=1,
                                      mode='nearest')
        except Exception:
            return 0.0, 0.0
        gx = 0.5 * (gxpc + gxqw.ravel())
        gy = 0.5 * (gypc + gyqw.ravel())
        r = Qw.ravel() - Pc
        wb = wspace * inside
        sel = wb > 0.02
        if int(np.count_nonzero(sel)) < 120:
            break
        ww = wb[sel]
        rr = r[sel]
        sw = float(ww.sum())
        if not np.isfinite(sw) or sw < 1e-9:
            break
        rr = rr - float((ww * rr).sum() / sw)
        rms = float(np.sqrt(max((ww * rr * rr).sum() / sw, 0.0)))
        med = float(np.median(rr))
        mad = 1.4826 * float(np.median(np.abs(rr - med)))
        sc = max(mad, 0.4 * rms, 1e-4)
        if not np.isfinite(sc) or sc < 1e-9:
            break
        wrob = 1.0 / (1.0 + (rr / (2.4 * sc)) ** 2)
        w = ww * wrob
        J = np.column_stack([gx[sel], gy[sel]])
        try:
            H = J.T @ (J * w[:, None])
            rhs = J.T @ (w * rr)
            ev = np.linalg.eigvalsh(H)
            if ev[1] <= 1e-10 or ev[0] < 0.04 * ev[1]:
                break
            tr = float(np.trace(H)) / 2.0
            reg = max(3e-3 * tr, 1e-9)
            Hr = H + np.eye(2) * reg
            dp = -np.linalg.solve(Hr, rhs)
        except Exception:
            break
        if not np.all(np.isfinite(dp)):
            break
        dp = np.clip(dp, -0.5, 0.5)
        du += float(dp[0])
        dv += float(dp[1])
        if abs(dp[0]) + abs(dp[1]) < 5e-4:
            break
    if not (np.isfinite(du) and np.isfinite(dv)):
        return 0.0, 0.0
    nrm = float(np.hypot(du, dv))
    if nrm > 1.0:
        du *= 1.0 / nrm
        dv *= 1.0 / nrm
    return float(du), float(dv)


def _estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if G is None:
        G = np.zeros_like(A)
    G = np.asarray(G, float)

    P, wA = _prep(A, G)
    Q, wB = _prep(B, G)

    eqA = int(np.count_nonzero(A == G))
    eqB = int(np.count_nonzero(B == G))
    eqcount = eqA + eqB
    masked = eqcount > 300

    if masked:
        gu, gv = _sym_global(P, Q, wA, wB, R=13)
        try:
            um, vm, z = _mask_corr(wA, wB, R=8)
            if (np.isfinite(z) and z > 9.0 and
                    np.isfinite(um) and np.isfinite(vm)):
                nm = float(np.hypot(um, vm))
                if 0.45 < nm < 3.3:
                    alpha = 0.72 if z > 16.0 else 0.35
                    gu = (1.0 - alpha) * gu + alpha * um
                    gv = (1.0 - alpha) * gv + alpha * vm
        except Exception:
            pass
        nrm = float(np.hypot(gu, gv))
        if np.isfinite(nrm):
            if nrm < 0.65 and nrm > 1e-6:
                gu *= 1.0 / nrm
                gv *= 1.0 / nrm
            elif nrm > 2.55:
                gu *= 2.0 / nrm
                gv *= 2.0 / nrm
        if not (np.isfinite(gu) and np.isfinite(gv)):
            gu, gv = 0.0, 0.0
        return float(np.clip(gu, -12.5, 12.5)), float(np.clip(gv, -12.5, 12.5))

    gu, gv = _sym_global(P, Q, wA, wB, R=13)

    samples = _patch_samples(P, Q)
    fit = _fit_plane(samples)
    if fit is None:
        return float(np.clip(gu, -12.5, 12.5)), float(np.clip(gv, -12.5, 12.5))

    cu, cv, medres, ns = fit
    loc_u, loc_v = float(cu[0]), float(cv[0])
    se = (medres + 0.02) / np.sqrt(float(max(ns, 1)))
    lr = float(np.hypot(loc_u - gu, loc_v - gv))
    slope_var = 2.5 * float(abs(cu[1]) + abs(cu[2]) + abs(cv[1]) + abs(cv[2]))
    hetero = ((medres > 0.52) or
              (lr > max(0.46, 3.0 * se)) or
              (slope_var > 1.55))

    if not hetero:
        return float(np.clip(gu, -12.5, 12.5)), float(np.clip(gv, -12.5, 12.5))

    p0 = np.array([loc_u, cu[1], cu[2], loc_v, cv[1], cv[2]], float)
    p0[0] = np.clip(p0[0], -11.5, 11.5)
    p0[3] = np.clip(p0[3], -11.5, 11.5)
    for k in (1, 2, 4, 5):
        p0[k] = np.clip(p0[k], -2.5, 2.5)

    p = _lk_affine(P, Q, p0)
    au, av = float(p[0]), float(p[3])
    if not (np.isfinite(au) and np.isfinite(av)):
        au, av = loc_u, loc_v

    if (medres < 0.40 and float(np.hypot(au - loc_u, av - loc_v)) > 2.3):
        au, av = loc_u, loc_v

    if (medres > 0.56 or slope_var > 1.85) and ns >= 6:
        sigw = 5.6 if ns >= 8 else 6.6
        du, dv = _local_delta(P, Q, np.array([au, p[1], p[2],
                                              av, p[4], p[5]], float),
                              sigw=sigw)
        au += 0.55 * du
        av += 0.55 * dv

    if not (np.isfinite(au) and np.isfinite(av)):
        au, av = loc_u, loc_v
    if not (np.isfinite(au) and np.isfinite(av)):
        au, av = gu, gv
    if not (np.isfinite(au) and np.isfinite(av)):
        return 0.0, 0.0
    return float(np.clip(au, -12.5, 12.5)), float(np.clip(av, -12.5, 12.5))


def estimate(A, B, G=None):
    try:
        if G is None:
            G = np.zeros_like(np.asarray(A, float))
        u, v = _estimate(A, B, G)
        if np.isfinite(u) and np.isfinite(v):
            return float(u), float(v)
    except Exception:
        pass
    try:
        A = np.asarray(A, float)
        B = np.asarray(B, float)
        if G is None:
            G = np.zeros_like(A)
        G = np.asarray(G, float)
        P, wA = _prep(A, G)
        Q, wB = _prep(B, G)
        u, v = _sym_global(P, Q, wA, wB, R=13)
        if np.isfinite(u) and np.isfinite(v):
            return float(u), float(v)
    except Exception:
        pass
    return 0.0, 0.0
