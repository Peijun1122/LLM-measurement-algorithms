import numpy as np
from scipy import ndimage as nd
from scipy import signal

_N = 128
_F = 64
_C = 63.5
_I = np.arange(_N, dtype=float)

_e = np.minimum(_I, _N - 1 - _I)
_t = np.clip(_e / 12.0, 0.0, 1.0)
_t = 0.5 - 0.5 * np.cos(np.pi * _t)
_TW = _t[:, None] * _t[None, :]

_Y, _X = np.mgrid[0:_N, 0:_N].astype(float)
_PR = 10
_PW = 27
_PH = _PW // 2
_OFFS = (-15, 0, 15)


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
    Hh, Ww = C.shape
    if not (1 <= j < Hh - 1 and 1 <= i < Ww - 1):
        return 0.0, 0.0
    cm = float(C[j, i])
    wd = C[j - 1:j + 2, i - 1:i + 2]
    dx = dy = 0.0
    ok = False
    if cm > 1e-12 and np.all(wd > 1e-12):
        try:
            z = np.log(wd)
            pts = []
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    x, y = float(ox), float(oy)
                    pts.append((1.0, x, y, x * x, y * y, x * y,
                                float(z[oy + 1, ox + 1])))
            P = np.asarray(pts, float)
            co = np.linalg.lstsq(P[:, :6], P[:, 6], rcond=None)[0]
            _, bx, by, dxx, dyy, dxy = co
            hxx, hxy, hyy = 2.0 * dxx, dxy, 2.0 * dyy
            det = hxx * hyy - hxy * hxy
            if hxx < -1e-10 and det > 1e-10:
                d = -np.linalg.solve(np.asarray([[hxx, hxy], [hxy, hyy]]),
                                     np.asarray([bx, by]))
                if np.all(np.isfinite(d)) and abs(d[0]) < 0.9 and abs(d[1]) < 0.9:
                    dx, dy = float(d[0]), float(d[1])
                    ok = True
        except Exception:
            ok = False
    if not ok:
        dx = _axis_sub(float(C[j, i - 1]), cm, float(C[j, i + 1]))
        dy = _axis_sub(float(C[j - 1, i]), cm, float(C[j + 1, i]))
    return float(np.clip(dx, -0.85, 0.85)), float(np.clip(dy, -0.85, 0.85))


def _prep_pair(A, B, G, masked):
    DA = A - G
    DB = B - G
    if masked:
        wA = (A != G).astype(float)
        wB = (B != G).astype(float)
        PA = nd.gaussian_filter(DA * wA, 0.55, mode='nearest')
        PB = nd.gaussian_filter(DB * wB, 0.55, mode='nearest')
    else:
        wA = np.ones_like(DA)
        wB = np.ones_like(DB)
        PA = nd.gaussian_filter(DA - nd.gaussian_filter(DA, 8.0, mode='nearest'),
                                0.55, mode='nearest')
        PB = nd.gaussian_filter(DB - nd.gaussian_filter(DB, 8.0, mode='nearest'),
                                0.55, mode='nearest')
    if not np.all(np.isfinite(PA)) or not np.all(np.isfinite(PB)):
        PA = np.nan_to_num(PA)
        PB = np.nan_to_num(PB)
    if masked:
        sa = PA[wA > 0.5]
        sb = PB[wB > 0.5]
        if sa.size > 0 and sb.size > 0:
            rms = float(np.sqrt(0.5 * (np.mean(sa * sa) + np.mean(sb * sb))))
        else:
            rms = 0.0
    else:
        rms = float(np.sqrt(0.5 * (np.mean(PA * PA) + np.mean(PB * PB))))
    if np.isfinite(rms) and rms > 1e-10:
        PA = PA / rms
        PB = PB / rms
    return PA, PB, wA, wB


def _global_corr(P, Q, wA, wB):
    wwA = _TW * wA
    wwB = _TW * wB
    sA = float(wwA.sum())
    sB = float(wwB.sum())
    if sA < 1e-8 or sB < 1e-8:
        return 0.0, 0.0
    mA = float((P * wwA).sum() / sA)
    mB = float((Q * wwB).sum() / sB)
    a = (P - mA) * wwA
    b = (Q - mB) * wwB
    Fa = np.fft.fft2(a)
    Fb = np.fft.fft2(b)
    C = np.fft.fftshift(np.fft.ifft2(np.conj(Fa) * Fb).real)
    R = 12
    x0 = _F - R
    x1 = _F + R + 1
    S = C[x0:x1, x0:x1]
    k = int(np.argmax(S))
    jj, ii = np.unravel_index(k, S.shape)
    j, i = jj + x0, ii + x0
    dx, dy = _subpix(C, j, i)
    u = float(i - _F + dx)
    v = float(j - _F + dy)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))


def _lk_translation(P, Q, wA, wB, u0, v0):
    u = float(np.clip(u0, -12.0, 12.0))
    v = float(np.clip(v0, -12.0, 12.0))
    for sig, iters, order in ((1.2, 3, 1), (0.5, 3, 1), (0.0, 4, 3)):
        if sig > 0.0:
            Pb = nd.gaussian_filter(P, sig, mode='nearest')
            Qb = nd.gaussian_filter(Q, sig, mode='nearest')
        else:
            Pb, Qb = P, Q
        gyp, gxp = np.gradient(Pb)
        gyq, gxq = np.gradient(Qb)
        Qspl = None
        if order == 3:
            try:
                Qspl = nd.spline_filter(Qb, order=3, mode='nearest')
            except Exception:
                Qspl = None
        for _ in range(iters):
            xx = _X + u
            yy = _Y + v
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
                wqf = nd.map_coordinates(wB, [yym, xxm], order=1,
                                          mode='nearest')
            except Exception:
                break
            wgt = _TW * wA * (wqf > 0.45) * inside
            sel = wgt > 0.02
            if int(np.count_nonzero(sel)) < 120:
                break
            r = (Qw - Pb).ravel()[sel]
            ww = wgt.ravel()[sel]
            sw = float(ww.sum())
            if not np.isfinite(sw) or sw < 1e-8:
                break
            r = r - float((ww * r).sum() / sw)
            med = float(np.median(r))
            mad = 1.4826 * float(np.median(np.abs(r - med)))
            rms = float(np.sqrt(max((ww * r * r).sum() / sw, 0.0)))
            sc = max(mad, 0.25 * rms, 1e-4)
            w = ww / (1.0 + (r / (2.5 * sc)) ** 2)
            gx = gxqw.ravel()[sel]
            gy = gyqw.ravel()[sel]
            hxx = float((w * gx * gx).sum())
            hxy = float((w * gx * gy).sum())
            hyy = float((w * gy * gy).sum())
            b0 = float((w * gx * r).sum())
            b1 = float((w * gy * r).sum())
            tr = hxx + hyy
            det = hxx * hyy - hxy * hxy
            if not np.isfinite(det) or tr < 1e-9 or det <= 1e-7 * tr * tr:
                break
            du = -(hyy * b0 - hxy * b1) / det
            dv = -(-hxy * b0 + hxx * b1) / det
            if not (np.isfinite(du) and np.isfinite(dv)):
                break
            du = float(np.clip(du, -0.8, 0.8))
            dv = float(np.clip(dv, -0.8, 0.8))
            u += du
            v += dv
            u = float(np.clip(u, -12.0, 12.0))
            v = float(np.clip(v, -12.0, 12.0))
            if abs(du) + abs(dv) < 8e-4:
                break
    if not (np.isfinite(u) and np.isfinite(v)):
        return float(u0), float(v0)
    return float(u), float(v)


def _uniform_est(P, Q, wA, wB, init=None):
    if init is None:
        gu, gv = _global_corr(P, Q, wA, wB)
    else:
        gu, gv = float(init[0]), float(init[1])
    ru, rv = _global_corr(Q, P, wB, wA)
    cu = 0.5 * (gu - ru)
    cv = 0.5 * (gv - rv)
    fu, fv = _lk_translation(P, Q, wA, wB, gu, gv)
    bu, bv = _lk_translation(Q, P, wB, wA, ru, rv)
    u = 0.5 * (fu - bu)
    v = 0.5 * (fv - bv)
    if (not np.isfinite(u)) or (not np.isfinite(v)):
        u, v = cu, cv
    elif np.hypot(fu + bu, fv + bv) > 1.1:
        u, v = cu, cv
    elif np.hypot(u - cu, v - cv) > 1.2:
        u, v = cu, cv
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))


def _patch_one(P, Q, cy, cx):
    y0 = cy - _PH
    x0 = cx - _PH
    yq0 = y0 - _PR
    xq0 = x0 - _PR
    yq1 = y0 + _PW + _PR
    xq1 = x0 + _PW + _PR
    if yq0 < 0 or xq0 < 0 or yq1 > _N or xq1 > _N:
        return None
    jj, ii = np.mgrid[-_PH:_PH + 1, -_PH:_PH + 1].astype(float)
    win = np.exp(-(ii * ii + jj * jj) / (2.0 * 6.5 * 6.5))
    Pp = P[y0:y0 + _PW, x0:x0 + _PW] * win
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
    if not np.isfinite(z) or z < 2.05:
        return None
    dx, dy = _subpix(C, jp, ip)
    u = float(ip - _PR + dx)
    v = float(jp - _PR + dy)
    if not (np.isfinite(u) and np.isfinite(v)) or abs(u) > 10.0 or abs(v) > 10.0:
        return None
    return (float(cx - _F), float(cy - _F), u, v, float(min(max(z, 0.4), 10.0)))


def _patch_samples(P, Q):
    out = []
    for oy in _OFFS:
        for ox in _OFFS:
            r = _patch_one(P, Q, _F + oy, _F + ox)
            if r is not None:
                out.append(r)
    return out


def _fit_plane(S):
    if len(S) < 4:
        return None
    A = np.asarray(S, float)
    rx, ry, u, v, z = A[:, 0], A[:, 1], A[:, 2], A[:, 3], A[:, 4]
    X = np.column_stack([np.ones_like(rx), rx / 10.0, ry / 10.0])
    base = np.clip(z - 1.2, 0.15, 6.0)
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
        w = base * np.minimum(1.0, 1.8 * med / (res + 1e-7))
    return cu, cv, float(np.median(res)), len(S)


def _lk_affine(P, Q, p0):
    p = np.array(p0, float)
    ys = np.arange(36, 92, dtype=float)
    Y, X = np.meshgrid(ys, ys, indexing='ij')
    dx = X - _C
    dy = Y - _C
    R2 = (dx * dx + dy * dy).ravel()
    xn = (dx / 10.0).ravel()
    yn = (dy / 10.0).ravel()
    PHI = np.column_stack([np.ones_like(xn), xn, yn])
    lo, hi = 36, 92

    scales = ((1.8, 4, 14.0), (0.8, 4, 10.5), (0.0, 5, 7.5))
    for sigb, niter, sigw in scales:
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
            wb = wspace * inside.ravel()
            sel = wb > 0.02
            if int(np.count_nonzero(sel)) < 180:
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
            J = np.concatenate([gx[sel, None] * Js, gy[sel, None] * Js], axis=1)
            try:
                H = J.T @ (J * w[:, None])
                rhs = J.T @ (w * rr)
                tr = float(np.trace(H)) / 6.0
                reg = max(2e-4 * tr, 1e-10)
                H += np.eye(6) * reg
                for k in (1, 2, 4, 5):
                    H[k, k] += 2.5 * reg
                dp = -np.linalg.solve(H, rhs)
            except Exception:
                break
            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[3] = np.clip(dp[3], -1.0, 1.0)
            for k in (1, 2, 4, 5):
                dp[k] = np.clip(dp[k], -0.45, 0.45)
            p += dp
            if float(np.max(np.abs(dp))) < 7e-4:
                break
    return p


def _score_field(P, Q, p):
    ys = np.arange(40, 88, dtype=float)
    Y, X = np.meshgrid(ys, ys, indexing='ij')
    dx = X - _C
    dy = Y - _C
    r2 = dx * dx + dy * dy
    xn = (dx / 10.0).ravel()
    yn = (dy / 10.0).ravel()
    PHI = np.column_stack([np.ones_like(xn), xn, yn])
    U = (PHI @ p[0:3]).reshape(X.shape)
    V = (PHI @ p[3:6]).reshape(X.shape)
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
    Pp = P[40:88, 40:88]
    w = np.exp(-r2 / (2.0 * 10.0 * 10.0)) * inside
    sw = float(w.sum())
    if not np.isfinite(sw) or sw < 1e-9:
        return -2.0
    mp = float(np.sum(w * Pp) / sw)
    mq = float(np.sum(w * Qw) / sw)
    da = Pp - mp
    db = Qw - mq
    num = float(np.sum(w * da * db))
    den = float(np.sqrt(np.sum(w * da * da) * np.sum(w * db * db)))
    if not np.isfinite(den) or den < 1e-12:
        return -2.0
    return num / den


def _local_refine(P, Q, p):
    ys = np.arange(42, 86, dtype=float)
    Y, X = np.meshgrid(ys, ys, indexing='ij')
    dxg = X - _C
    dyg = Y - _C
    R2 = dxg * dxg + dyg * dyg
    xn = (dxg / 10.0).ravel()
    yn = (dyg / 10.0).ravel()
    PHI = np.column_stack([np.ones_like(xn), xn, yn])
    U = (PHI @ p[0:3]).reshape(X.shape)
    V = (PHI @ p[3:6]).reshape(X.shape)
    Pc = P[42:86, 42:86].ravel()
    du = 0.0
    dv = 0.0
    gyp, gxp = np.gradient(P)
    gxpc = gxp[42:86, 42:86].ravel()
    gypc = gyp[42:86, 42:86].ravel()
    try:
        Qspl = nd.spline_filter(Q, order=3, mode='nearest')
    except Exception:
        Qspl = None
    for sig, iters in ((7.5, 2), (5.5, 2)):
        wspace = np.exp(-R2 / (2.0 * sig * sig))
        for _ in range(iters):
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
                    gxq = np.gradient(Q)
                    gxqw = nd.map_coordinates(gxq[1], [yym, xxm], order=1,
                                              mode='nearest')
                    gyqw = nd.map_coordinates(gxq[0], [yym, xxm], order=1,
                                              mode='nearest')
                else:
                    Qw = nd.map_coordinates(Q, [yym, xxm], order=1, mode='nearest')
                    qy, qx = np.gradient(Q)
                    gxqw = nd.map_coordinates(qx, [yym, xxm], order=1, mode='nearest')
                    gyqw = nd.map_coordinates(qy, [yym, xxm], order=1, mode='nearest')
            except Exception:
                return float(p[0]), float(p[3])
            gx = 0.5 * (gxpc + gxqw.ravel())
            gy = 0.5 * (gypc + gyqw.ravel())
            r = Qw.ravel() - Pc
            wb = wspace.ravel() * inside.ravel()
            sel = wb > 0.02
            if int(np.count_nonzero(sel)) < 100:
                break
            ww = wb[sel]
            rr = r[sel]
            sw = float(ww.sum())
            if not np.isfinite(sw) or sw < 1e-8:
                break
            rr = rr - float((ww * rr).sum() / sw)
            med = float(np.median(rr))
            mad = 1.4826 * float(np.median(np.abs(rr - med)))
            rms = float(np.sqrt(max((ww * rr * rr).sum() / sw, 0.0)))
            sc = max(mad, 0.25 * rms, 1e-4)
            w = ww / (1.0 + (rr / (2.5 * sc)) ** 2)
            gxs = gx[sel]
            gys = gy[sel]
            hxx = float((w * gxs * gxs).sum())
            hxy = float((w * gxs * gys).sum())
            hyy = float((w * gys * gys).sum())
            b0 = float((w * gxs * rr).sum())
            b1 = float((w * gys * rr).sum())
            tr = hxx + hyy
            det = hxx * hyy - hxy * hxy
            if not np.isfinite(det) or tr < 1e-9 or det <= 2e-4 * tr * tr:
                break
            au = -(hyy * b0 - hxy * b1) / det
            av = -(-hxy * b0 + hxx * b1) / det
            if not (np.isfinite(au) and np.isfinite(av)):
                break
            au = float(np.clip(au, -0.55, 0.55))
            av = float(np.clip(av, -0.55, 0.55))
            du += au
            dv += av
            if abs(au) + abs(av) < 8e-4:
                break
    if not (np.isfinite(du) and np.isfinite(dv)) or np.hypot(du, dv) > 1.3:
        du = dv = 0.0
    return float(p[0] + du), float(p[3] + dv)


def _estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if G is None:
        G = np.zeros_like(A)
    G = np.asarray(G, float)

    eqA = int(np.count_nonzero(A == G))
    eqB = int(np.count_nonzero(B == G))
    masked = (eqA > 100) and (eqB > 100)

    P, Q, wA, wB = _prep_pair(A, B, G, masked)

    if masked:
        u, v = _uniform_est(P, Q, wA, wB)
        if not (np.isfinite(u) and np.isfinite(v)):
            return 0.0, 0.0
        return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))

    gu, gv = _global_corr(P, Q, wA, wB)
    samples = _patch_samples(P, Q)
    fit = _fit_plane(samples)

    if fit is None:
        p0 = np.array([gu, 0.0, 0.0, gv, 0.0, 0.0], float)
        hetero_hint = True
    else:
        cu, cv, medres, ns = fit
        lr = float(np.hypot(cu[0] - gu, cv[0] - gv))
        slope_amp = max(float(np.hypot(cu[1], cu[2])),
                        float(np.hypot(cv[1], cv[2])))
        hetero_hint = (medres > 0.40) or (lr > 0.36) or (slope_amp > 0.55)
        p0 = np.array([cu[0], cu[1], cu[2], cv[0], cv[1], cv[2]], float)

    for k in (1, 2, 4, 5):
        p0[k] = float(np.clip(p0[k], -2.5, 2.5))
    p0[0] = float(np.clip(p0[0], -11.5, 11.5))
    p0[3] = float(np.clip(p0[3], -11.5, 11.5))

    if not hetero_hint:
        u, v = _uniform_est(P, Q, wA, wB, init=(gu, gv))
        if not (np.isfinite(u) and np.isfinite(v)):
            return 0.0, 0.0
        return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))

    p = _lk_affine(P, Q, p0)
    pg = np.array([gu, 0.0, 0.0, gv, 0.0, 0.0], float)
    if not np.all(np.isfinite(p)):
        p = p0 if np.all(np.isfinite(p0)) else pg

    sf = _score_field(P, Q, p)
    sg = _score_field(P, Q, pg)
    if (not np.isfinite(sf)) or sg > sf + 0.008:
        u, v = _uniform_est(P, Q, wA, wB, init=(gu, gv))
        if not (np.isfinite(u) and np.isfinite(v)):
            return 0.0, 0.0
        return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))

    slope_amp = max(float(abs(p[1]) + abs(p[2])),
                    float(abs(p[4]) + abs(p[5])))
    coherent = (slope_amp * 1.2 < 0.17 and
                abs(p[0] - gu) < 0.20 and abs(p[3] - gv) < 0.20)
    if coherent:
        u, v = _uniform_est(P, Q, wA, wB, init=(gu, gv))
        if not (np.isfinite(u) and np.isfinite(v)):
            return 0.0, 0.0
        return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))

    u, v = _local_refine(P, Q, p)
    if not (np.isfinite(u) and np.isfinite(v)):
        u, v = gp = (float(p[0]), float(p[3]))
    if not (np.isfinite(u) and np.isfinite(v)):
        u, v = gu, gv
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))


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
        P, Q, wA, wB = _prep_pair(A, B, G, False)
        u, v = _uniform_est(P, Q, wA, wB)
        if np.isfinite(u) and np.isfinite(v):
            return float(u), float(v)
    except Exception:
        pass
    return 0.0, 0.0
