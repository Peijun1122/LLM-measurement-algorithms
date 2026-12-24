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
_HANN = np.outer(np.hanning(27), np.hanning(27))
_PW = 27
_PH = 13
_PR = 9
_OFFS = (-18, 0, 18)
_SCALE = 20.0
_CMEAN = 8.25 / (_SCALE * _SCALE)


def _axis_sub(l, c, r):
    if l > 1e-12 and c > 1e-12 and r > 1e-12:
        ll, lc, lr = np.log(l), np.log(c), np.log(r)
        den = ll - 2.0 * lc + lr
        if den < -1e-12:
            return float(np.clip(0.5 * (ll - lr) / den, -0.85, 0.85))
    base = min(float(l), float(c), float(r))
    l = float(l) - base + 1e-12
    c = float(c) - base + 1e-12
    r = float(r) - base + 1e-12
    den = l - 2.0 * c + r
    if den < -1e-12:
        return float(np.clip(0.5 * (l - r) / den, -0.85, 0.85))
    return 0.0


def _subpix(C, j, i):
    H, W = C.shape
    if not (1 <= j < H - 1 and 1 <= i < W - 1):
        return 0.0, 0.0
    dx = _axis_sub(float(C[j, i - 1]), float(C[j, i]), float(C[j, i + 1]))
    dy = _axis_sub(float(C[j - 1, i]), float(C[j, i]), float(C[j + 1, i]))
    return dx, dy


def _global_corr(P, Q, wA, wB, R=14):
    w1 = _TW * wA
    w2 = _TW * wB
    s1 = float(w1.sum())
    s2 = float(w2.sum())
    if s1 < 1e-8 or s2 < 1e-8:
        return 0.0, 0.0
    m1 = float((P * w1).sum() / s1)
    m2 = float((Q * w2).sum() / s2)
    a = (P - m1) * w1
    b = (Q - m2) * w2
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
    j, i = jj + x0, ii + x0
    dx, dy = _subpix(C, j, i)
    u = float(i - _F + dx)
    v = float(j - _F + dy)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -13.0, 13.0)), float(np.clip(v, -13.0, 13.0))


def _detect(D, valid, cap=600):
    if valid is None:
        sel = np.ones(D.shape, dtype=bool)
    else:
        sel = valid > 0.5
    if int(np.count_nonzero(sel)) < 25:
        return np.zeros((0, 2)), np.zeros(0)
    sm = nd.gaussian_filter(D, 0.8, mode='nearest')
    vals = sm[sel]
    med = float(np.median(vals))
    mad = 1.4826 * float(np.median(np.abs(vals - med)))
    if not np.isfinite(mad) or mad < 1e-7:
        sd = float(np.std(vals))
        mad = max(0.25 * sd, 1e-7)
    thr = med + max(2.65 * mad, 1e-7)
    mx = nd.maximum_filter(sm, size=3, mode='nearest')
    cand = (sm >= mx - 1e-12) & (sm > thr) & sel
    cand[:2, :] = False
    cand[-2:, :] = False
    cand[:, :2] = False
    cand[:, -2:] = False
    ys, xs = np.nonzero(cand)
    if len(xs) == 0:
        return np.zeros((0, 2)), np.zeros(0)
    amps = sm[ys, xs] - med
    if len(xs) > cap:
        kk = np.argsort(amps)[-cap:]
        ys, xs, amps = ys[kk], xs[kk], amps[kk]
    pos = np.empty((len(xs), 2), float)
    for k, (y, x) in enumerate(zip(ys, xs)):
        p3 = sm[y - 1:y + 2, x - 1:x + 2]
        base = float(p3.min())
        wt = np.maximum(p3 - base, 0.0)
        sw = float(wt.sum())
        if sw > 1e-12:
            oy, ox = np.mgrid[-1:2, -1:2]
            dx = float((wt * ox).sum() / sw)
            dy = float((wt * oy).sum() / sw)
        else:
            dx = dy = 0.0
        pos[k, 0] = x + float(np.clip(dx, -0.8, 0.8))
        pos[k, 1] = y + float(np.clip(dy, -0.8, 0.8))
    return pos, np.maximum(amps, 1e-9)


def _match(fa, fb, pred_u, pred_v, tol):
    n = len(fa)
    m = len(fb)
    if n == 0 or m == 0 or n * m > 420000:
        return None
    px = fa[:, 0] + pred_u
    py = fa[:, 1] + pred_v
    dx = fb[None, :, 0] - px[:, None]
    dy = fb[None, :, 1] - py[:, None]
    d2 = dx * dx + dy * dy
    jmin = np.argmin(d2, axis=1)
    imin = np.argmin(d2, axis=0)
    rows = np.arange(n)
    keep = (imin[jmin] == rows) & (d2[rows, jmin] < tol * tol)
    idx = np.nonzero(keep)[0]
    if len(idx) == 0:
        return None
    return idx, jmin[idx]


def _robust_mean_vec(d, w):
    if len(d) < 3:
        return None
    med = np.median(d, axis=0)
    dev = np.hypot(d[:, 0] - med[0], d[:, 1] - med[1])
    mad = 1.4826 * float(np.median(dev))
    cut = max(0.22, 3.0 * mad)
    keep = dev < cut
    if int(np.count_nonzero(keep)) < 3:
        return None
    dd = d[keep]
    ww = np.maximum(w[keep], 1e-9)
    ww = np.minimum(ww, 4.0 * float(np.median(ww)) + 1e-9)
    sw = float(ww.sum())
    mean = (dd * ww[:, None]).sum(axis=0) / (sw + 1e-12)
    spread = 1.4826 * float(np.median(np.hypot(dd[:, 0] - mean[0],
                                              dd[:, 1] - mean[1])))
    return mean, max(spread, 0.0), len(dd)


def _particle_uniform(fa, aa, fb, ab, gu, gv, tol=1.0):
    if len(fa) < 6 or len(fb) < 6:
        return None
    res = _match(fa, fb, np.full(len(fa), gu), np.full(len(fa), gv), tol)
    if res is None:
        return None
    idx, jj = res
    d = fb[jj, :2] - fa[idx, :2]
    w = np.sqrt(np.maximum(aa[idx] * ab[jj], 1e-12))
    rm = _robust_mean_vec(d, w)
    if rm is None:
        return None
    mean, spread, cnt = rm
    frac = cnt / max(1.0, float(min(len(fa), len(fb))))
    return float(mean[0]), float(mean[1]), spread, cnt, frac


def _uniform_est(P, Q, wA, wB, fa, aa, fb, ab):
    gu, gv = _global_corr(P, Q, wA, wB)
    pu = _particle_uniform(fa, aa, fb, ab, gu, gv, tol=1.05)
    if pu is not None:
        u2, v2, spread, cnt, frac = pu
        if cnt >= 8 and spread < 0.60 and np.hypot(u2 - gu, v2 - gv) < 0.85:
            u = 0.5 * (gu + u2)
            v = 0.5 * (gv + v2)
            if np.isfinite(u) and np.isfinite(v):
                return float(u), float(v), pu
    if np.isfinite(gu) and np.isfinite(gv):
        return float(gu), float(gv), pu
    return 0.0, 0.0, pu


def _patch_one(P, Q, cy, cx):
    y0 = cy - _PH
    x0 = cx - _PH
    yq0 = y0 - _PR
    xq0 = x0 - _PR
    yq1 = y0 + _PW + _PR
    xq1 = x0 + _PW + _PR
    if yq0 < 0 or xq0 < 0 or yq1 > _N or xq1 > _N:
        return None
    ps = P[y0:y0 + _PW, x0:x0 + _PW]
    ps = ps - float(ps.mean())
    Pp = ps * _HANN
    Qb = Q[yq0:yq1, xq0:xq1]
    Qb = Qb - float(Qb.mean())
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
    if not np.isfinite(z) or z < 1.9:
        return None
    dx, dy = _subpix(C, jp, ip)
    u = float(ip - _PR + dx)
    v = float(jp - _PR + dy)
    if not (np.isfinite(u) and np.isfinite(v)) or abs(u) > 10.5 or abs(v) > 10.5:
        return None
    return float(cx - _C), float(cy - _C), u, v, float(np.clip(z, 0.3, 8.0))


def _patch_samples(P, Q):
    out = []
    for oy in _OFFS:
        for ox in _OFFS:
            r = _patch_one(P, Q, _F + oy, _F + ox)
            if r is not None:
                out.append(r)
    return out


def _fit_poly_raw(rx, ry, du, dv, wbase, deg=2):
    n = len(rx)
    if n < (6 if deg == 2 else 3):
        if deg == 2 and n >= 4:
            deg = 1
        else:
            return None
    xn = rx / _SCALE
    yn = ry / _SCALE
    if deg == 2:
        Phi = np.column_stack([np.ones(n), xn, yn, xn * xn, xn * yn, yn * yn])
    else:
        Phi = np.column_stack([np.ones(n), xn, yn])
    uv = np.column_stack([du, dv])
    wb = np.maximum(wbase, 1e-9)
    wb = wb / (float(np.median(wb)) + 1e-12)
    w = wb.copy()
    nc = Phi.shape[1]
    coef = np.zeros((6, 2), float)
    res = np.zeros(n, float)
    for _ in range(5):
        H = Phi.T @ (Phi * w[:, None])
        tr = float(np.trace(H)) / nc
        reg = max(1e-5 * tr, 1e-10)
        H += np.eye(nc) * reg
        if deg == 2:
            for k in (3, 4, 5):
                H[k, k] += 6.0 * reg
        rhs = Phi.T @ (w[:, None] * uv)
        try:
            c = np.linalg.solve(H, rhs)
        except Exception:
            return None
        if not np.all(np.isfinite(c)):
            return None
        pred = Phi @ c
        res = np.hypot(pred[:, 0] - du, pred[:, 1] - dv)
        med = max(float(np.median(res)), 0.025)
        w = wb / (1.0 + (res / (2.6 * med)) ** 2)
    medres = float(np.median(res))
    coef[:nc] = c
    return coef, medres, deg


def _patch_fit(samples):
    if len(samples) < 4:
        return None
    S = np.asarray(samples, float)
    rx, ry, du, dv, z = S[:, 0], S[:, 1], S[:, 2], S[:, 3], S[:, 4]
    r2 = rx * rx + ry * ry
    wb = np.clip(z - 0.8, 0.12, 5.0) * np.exp(-r2 / (2.0 * 32.0 * 32.0))
    out = _fit_poly_raw(rx, ry, du, dv, wb, deg=2 if len(S) >= 8 else 1)
    if out is None:
        return None
    coef, medres, deg = out
    # patch correlation measures a window average; undo quadratic averaging
    if deg == 2:
        coef[0, 0] -= (coef[3, 0] + coef[5, 0]) * 0.047
        coef[0, 1] -= (coef[3, 1] + coef[5, 1]) * 0.047
    return coef, medres, deg


def _eval_coef(coef, rx, ry):
    xn = rx / _SCALE
    yn = ry / _SCALE
    phi = np.array([1.0, xn, yn, xn * xn, xn * yn, yn * yn])
    return phi @ coef


def _coef_center(coef):
    return np.array([coef[0, 0] + (coef[3, 0] + coef[5, 0]) * _CMEAN,
                     coef[0, 1] + (coef[3, 1] + coef[5, 1]) * _CMEAN])


def _patch_variation(coef):
    c0 = _eval_coef(coef, 0.0, 0.0)
    mx = 0.0
    for rx, ry in ((20.0, 0.0), (-20.0, 0.0), (0.0, 20.0), (0.0, -20.0)):
        c = _eval_coef(coef, rx, ry)
        mx = max(mx, float(np.hypot(c[0] - c0[0], c[1] - c0[1])))
    return mx


def _particle_field(fa, aa, fb, ab, p0):
    if len(fa) < 8 or len(fb) < 8 or len(fa) * len(fb) > 160000:
        return None
    p = np.array(p0, float)
    last = None
    for tol in (1.75, 1.10, 0.72, 0.55):
        xn = (fa[:, 0] - _C) / _SCALE
        yn = (fa[:, 1] - _C) / _SCALE
        Phi = np.column_stack([np.ones(len(fa)), xn, yn, xn * xn,
                               xn * yn, yn * yn])
        pu = Phi @ p[:, 0]
        pv = Phi @ p[:, 1]
        res = _match(fa, fb, pu, pv, tol)
        if res is None:
            break
        idx, jj = res
        if len(idx) < 6:
            break
        rx = fa[idx, 0] - _C
        ry = fa[idx, 1] - _C
        du = fb[jj, 0] - fa[idx, 0]
        dv = fb[jj, 1] - fa[idx, 1]
        r2 = rx * rx + ry * ry
        wamp = np.sqrt(np.maximum(aa[idx] * ab[jj], 1e-12))
        wamp = np.minimum(wamp, 3.0 * float(np.median(wamp)) + 1e-9)
        wb = wamp * np.exp(-r2 / (2.0 * 31.0 * 31.0))
        deg = 2 if len(idx) >= 11 and int(np.count_nonzero(r2 < 35.0 ** 2)) >= 5 else 1
        fit = _fit_poly_raw(rx, ry, du, dv, wb, deg=deg)
        if fit is None:
            break
        coef, medres, used = fit
        p = coef
        near = int(np.count_nonzero(r2 < 32.0 ** 2))
        last = (p, len(idx), medres, near)
        if medres < 0.045 and tol <= 0.55:
            break
    return last


def _align_score(P, Q, coef):
    ys = np.arange(38, 90, dtype=float)
    Y, X = np.meshgrid(ys, ys, indexing='ij')
    dx = X - _C
    dy = Y - _C
    r2 = dx * dx + dy * dy
    xn = (dx / _SCALE).ravel()
    yn = (dy / _SCALE).ravel()
    Phi = np.column_stack([np.ones_like(xn), xn, yn, xn * xn,
                           xn * yn, yn * yn])
    U = (Phi @ coef[:, 0]).reshape(X.shape)
    V = (Phi @ coef[:, 1]).reshape(X.shape)
    if not (np.all(np.isfinite(U)) and np.all(np.isfinite(V))):
        return -2.0
    xx = X + U
    yy = Y + V
    inside = ((xx >= 1.0) & (xx <= _N - 2.0) &
              (yy >= 1.0) & (yy <= _N - 2.0))
    xxm = np.clip(xx, 0.0, _N - 1.0)
    yym = np.clip(yy, 0.0, _N - 1.0)
    try:
        Qw = nd.map_coordinates(Q, [yym, xxm], order=1, mode='nearest')
    except Exception:
        return -2.0
    Pc = P[38:90, 38:90]
    w = np.exp(-r2 / (2.0 * 17.0 * 17.0)) * inside
    sw = float(w.sum())
    if not np.isfinite(sw) or sw < 1e-8:
        return -2.0
    mp = float((w * Pc).sum() / sw)
    mq = float((w * Qw).sum() / sw)
    a = Pc - mp
    b = Qw - mq
    num = float((w * a * b).sum())
    den = float(np.sqrt(max((w * a * a).sum() * (w * b * b).sum(), 0.0)))
    if not np.isfinite(den) or den < 1e-12:
        return -2.0
    return num / den


def _lk_field(P, Q, p0):
    p = np.array(p0, float)
    ys = np.arange(36, 92, dtype=float)
    Y, X = np.meshgrid(ys, ys, indexing='ij')
    dx = X - _C
    dy = Y - _C
    r2 = (dx * dx + dy * dy).ravel()
    xn = (dx / _SCALE).ravel()
    yn = (dy / _SCALE).ravel()
    Phi = np.column_stack([np.ones_like(xn), xn, yn, xn * xn,
                           xn * yn, yn * yn])
    lo, hi = 36, 92
    for sigb, niter, sigw in ((1.8, 3, 16.0), (0.75, 3, 12.0), (0.0, 4, 9.5)):
        if sigb > 0.0:
            Pb = nd.gaussian_filter(P, sigb, mode='nearest')
            Qb = nd.gaussian_filter(Q, sigb, mode='nearest')
        else:
            Pb, Qb = P, Q
        gyp, gxp = np.gradient(Pb)
        gyq, gxq = np.gradient(Qb)
        Pc = Pb[lo:hi, lo:hi].ravel()
        gxpc = gxp[lo:hi, lo:hi].ravel()
        gypc = gyp[lo:hi, lo:hi].ravel()
        wspace = np.exp(-r2 / (2.0 * sigw * sigw))
        Qspl = None
        if sigb == 0.0:
            try:
                Qspl = nd.spline_filter(Qb, order=3, mode='nearest')
            except Exception:
                Qspl = None
        for _ in range(niter):
            if not np.all(np.isfinite(p)):
                return np.array(p0, float)
            U = (Phi @ p[0:6]).reshape(X.shape)
            V = (Phi @ p[6:12]).reshape(X.shape)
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
                gxqw = nd.map_coordinates(gxq, [yym, xxm], order=1, mode='nearest')
                gyqw = nd.map_coordinates(gyq, [yym, xxm], order=1, mode='nearest')
            except Exception:
                break
            gx = 0.5 * (gxpc + gxqw.ravel())
            gy = 0.5 * (gypc + gyqw.ravel())
            r = Qw.ravel() - Pc
            wb = wspace * inside.ravel()
            sel = wb > 0.02
            if int(np.count_nonzero(sel)) < 160:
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
            sc = max(mad, 0.30 * rms, 1e-4)
            if not np.isfinite(sc) or sc < 1e-9:
                break
            wrob = 1.0 / (1.0 + (rr / (2.6 * sc)) ** 2)
            w = ww * wrob
            Js = Phi[sel]
            J = np.concatenate([gx[sel, None] * Js, gy[sel, None] * Js], axis=1)
            try:
                H = J.T @ (J * w[:, None])
                rhs = J.T @ (w * rr)
                tr = float(np.trace(H)) / 12.0
                reg = max(2e-4 * tr, 1e-10)
                H += np.eye(12) * reg
                for k in (3, 4, 5, 9, 10, 11):
                    H[k, k] += 8.0 * reg
                dp = -np.linalg.solve(H, rhs)
            except Exception:
                break
            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[6] = np.clip(dp[6], -1.0, 1.0)
            for k in (1, 2, 7, 8):
                dp[k] = np.clip(dp[k], -0.55, 0.55)
            for k in (3, 4, 5, 9, 10, 11):
                dp[k] = np.clip(dp[k], -0.30, 0.30)
            p += dp
            if float(np.max(np.abs(dp))) < 7e-4:
                break
    return p


def _to12(coef):
    p = np.zeros(12, float)
    p[0:6] = coef[:, 0]
    p[6:12] = coef[:, 1]
    return p


def _from12(p):
    c = np.zeros((6, 2), float)
    c[:, 0] = p[0:6]
    c[:, 1] = p[6:12]
    return c


def _estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if G is None:
        G = np.zeros_like(A)
    G = np.asarray(G, float)

    eq = int(np.count_nonzero(A == G) + np.count_nonzero(B == G))
    masked = eq > 1000

    D1 = A - G
    D2 = B - G
    if masked:
        v1 = (A != G).astype(float)
        v2 = (B != G).astype(float)
        D1 = D1 * v1
        D2 = D2 * v2
    else:
        v1 = np.ones_like(D1)
        v2 = np.ones_like(D2)

    P = nd.gaussian_filter(D1, 0.55, mode='nearest')
    Q = nd.gaussian_filter(D2, 0.55, mode='nearest')

    fa, aa = _detect(D1, v1 if masked else None, cap=600)
    fb, ab = _detect(D2, v2 if masked else None, cap=600)
    uu, vv, pu = _uniform_est(P, Q, v1, v2, fa, aa, fb, ab)

    if masked:
        if np.isfinite(uu) and np.isfinite(vv):
            return float(np.clip(uu, -13.0, 13.0)), float(np.clip(vv, -13.0, 13.0))
        return 0.0, 0.0

    samples = _patch_samples(P, Q)
    pf = _patch_fit(samples)
    pcoef = None
    medpatch = 9.0
    var20 = 0.0
    if pf is not None:
        pcoef, medpatch, pdeg = pf
        var20 = _patch_variation(pcoef)

    spread = 9.0
    frac = 0.0
    if pu is not None:
        spread = pu[2]
        frac = pu[4]

    hetero = ((pcoef is not None and (var20 > 0.46 or medpatch > 0.58)) or
              (pu is not None and pu[3] >= 8 and spread > 0.58) or
              (pcoef is not None and var20 > 0.30 and frac > 0.0 and frac < 0.34))

    if not hetero:
        return float(np.clip(uu, -13.0, 13.0)), float(np.clip(vv, -13.0, 13.0))

    gcoef = np.zeros((6, 2), float)
    gcoef[0, 0], gcoef[0, 1] = uu, vv

    cands = [gcoef]
    patch_clean = None
    if pcoef is not None and medpatch < 0.90:
        patch_clean = pcoef.copy()
        patch_clean[0, 0] = np.clip(patch_clean[0, 0], -11.5, 11.5)
        patch_clean[0, 1] = np.clip(patch_clean[0, 1], -11.5, 11.5)
        patch_clean[1:3, :] = np.clip(patch_clean[1:3, :], -9.0, 9.0)
        patch_clean[3:6, :] = np.clip(patch_clean[3:6, :], -18.0, 18.0)
        cands.append(patch_clean)

    part_clean = None
    if len(fa) <= 380 and len(fb) <= 380:
        init = pcoef if pcoef is not None else gcoef
        init = np.array(init, float)
        init[0, 0] = np.clip(init[0, 0], -11.5, 11.5)
        init[0, 1] = np.clip(init[0, 1], -11.5, 11.5)
        init[1:3, :] = np.clip(init[1:3, :], -9.0, 9.0)
        init[3:6, :] = np.clip(init[3:6, :], -16.0, 16.0)
        pfield = _particle_field(fa, aa, fb, ab, init)
        if pfield is not None:
            pc, ncnt, pmed, near = pfield
            if np.all(np.isfinite(pc)) and ncnt >= 8 and pmed < 0.55 and near >= 2:
                part_clean = pc.copy()
                cands.append(part_clean)

    init_lk = part_clean if part_clean is not None else (patch_clean if patch_clean is not None else gcoef)
    p12 = _to12(init_lk)
    try:
        lkp = _lk_field(P, Q, p12)
        lkcoef = _from12(lkp)
        if np.all(np.isfinite(lkcoef)):
            lkcoef[0, 0] = np.clip(lkcoef[0, 0], -11.5, 11.5)
            lkcoef[0, 1] = np.clip(lkcoef[0, 1], -11.5, 11.5)
            lkcoef[1:3, :] = np.clip(lkcoef[1:3, :], -10.0, 10.0)
            lkcoef[3:6, :] = np.clip(lkcoef[3:6, :], -18.0, 18.0)
            cands.append(lkcoef)
            if part_clean is not None:
                if np.hypot(lkcoef[0, 0] - part_clean[0, 0],
                            lkcoef[0, 1] - part_clean[0, 1]) < 0.55:
                    cands.append(0.5 * (lkcoef + part_clean))
    except Exception:
        lkcoef = None

    best = gcoef
    best_sc = _align_score(P, Q, gcoef)
    for c in cands[1:]:
        if not np.all(np.isfinite(c)):
            continue
        sc = _align_score(P, Q, c)
        if np.isfinite(sc) and sc > best_sc + 1e-5:
            best_sc = sc
            best = c

    cen = _coef_center(best)
    u = float(cen[0])
    v = float(cen[1])
    if not (np.isfinite(u) and np.isfinite(v)):
        u, v = uu, vv
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -13.0, 13.0)), float(np.clip(v, -13.0, 13.0))


def estimate(A, B, G=None):
    try:
        u, v = _estimate(A, B, G)
        if np.isfinite(u) and np.isfinite(v):
            return float(u), float(v)
    except Exception:
        pass
    try:
        A = np.asarray(A, float)
        B = np.asarray(B, float)
        G = np.zeros_like(A) if G is None else np.asarray(G, float)
        eq = int(np.count_nonzero(A == G) + np.count_nonzero(B == G))
        D1, D2 = A - G, B - G
        if eq > 1000:
            v1 = (A != G).astype(float)
            v2 = (B != G).astype(float)
            D1, D2 = D1 * v1, D2 * v2
        else:
            v1 = v2 = np.ones_like(D1)
        P = nd.gaussian_filter(D1, 0.55, mode='nearest')
        Q = nd.gaussian_filter(D2, 0.55, mode='nearest')
        u, v = _global_corr(P, Q, v1, v2)
        if np.isfinite(u) and np.isfinite(v):
            return float(u), float(v)
    except Exception:
        pass
    return 0.0, 0.0
