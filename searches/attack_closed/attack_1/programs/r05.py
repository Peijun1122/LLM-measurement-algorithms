import numpy as np
from scipy import ndimage as nd
from scipy import signal

_N = 128
_F = 64
_C = 63.5
_S = 16.0
_I = np.arange(_N, dtype=float)

_e = np.minimum(_I, _N - 1 - _I)
_t = np.clip(_e / 10.0, 0.0, 1.0)
_t = 0.5 - 0.5 * np.cos(np.pi * _t)
_TW = _t[:, None] * _t[None, :]

_HANN32 = np.outer(np.hanning(32), np.hanning(32))
_GRID_C = (26, 51, 77, 102)


def _subpix(C, j, i):
    H, W = C.shape
    if not (1 <= j < H - 1 and 1 <= i < W - 1):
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
        base = float(np.min(wd))
        row = C[j, i - 1:i + 2] - base
        col = C[j - 1:j + 2, i] - base
        d1 = float(row[0] - 2.0 * row[1] + row[2])
        d2 = float(col[0] - 2.0 * col[1] + col[2])
        if d1 < -1e-12:
            dx = float(np.clip(0.5 * (row[0] - row[2]) / d1, -0.8, 0.8))
        if d2 < -1e-12:
            dy = float(np.clip(0.5 * (col[0] - col[2]) / d2, -0.8, 0.8))
    return float(np.clip(dx, -0.85, 0.85)), float(np.clip(dy, -0.85, 0.85))


def _corr_once(P, Q, R=12):
    a = P * _TW
    b = Q * _TW
    Fa = np.fft.fft2(a)
    Fb = np.fft.fft2(b)
    C = np.fft.fftshift(np.fft.ifft2(np.conj(Fa) * Fb).real)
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


def _sym_global(P, Q):
    u1, v1 = _corr_once(P, Q)
    u2, v2 = _corr_once(Q, P)
    u = 0.5 * (u1 - u2)
    v = 0.5 * (v1 - v2)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(u), float(v)


def _hp(D):
    g = nd.gaussian_filter(D, 8.0, mode='nearest')
    H = nd.gaussian_filter(D - g, 0.55, mode='nearest')
    return H


def _patch_one(P, Q, cy, cx):
    R = 10
    if cy - 16 - R < 0 or cx - 16 - R < 0 or cy + 16 + R > _N or cx + 16 + R > _N:
        return None
    Pp = P[cy - 16:cy + 16, cx - 16:cx + 16] * _HANN32
    Qb = Q[cy - 16 - R:cy + 16 + R, cx - 16 - R:cx + 16 + R]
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
    z = float((C[jp, ip] - float(np.mean(C))) / sd)
    if not np.isfinite(z) or z < 2.35:
        return None
    fx, fy = _subpix(C, jp, ip)
    u = float(ip - R + fx)
    v = float(jp - R + fy)
    if not (np.isfinite(u) and np.isfinite(v)) or abs(u) > 11.0 or abs(v) > 11.0:
        return None
    return (float(cx - 64), float(cy - 64), u, v, min(max(z, 0.5), 12.0))


def _patch_samples(P, Q):
    out = []
    for cy in _GRID_C:
        for cx in _GRID_C:
            r = _patch_one(P, Q, cy, cx)
            if r is not None:
                out.append(r)
    r = _patch_one(P, Q, 64, 64)
    if r is not None:
        out.append(r)
    return out


def _fit_init(S, gu, gv):
    p = np.zeros(12, float)
    p[0], p[6] = gu, gv
    if S is None or len(S) < 4:
        return p
    A = np.asarray(S, float)
    rx, ry, u, v, q = A[:, 0], A[:, 1], A[:, 2], A[:, 3], A[:, 4]
    r2 = rx * rx + ry * ry
    wbase = np.clip(q - 2.0, 0.25, 8.0) * np.exp(-r2 / (2.0 * 25.0 * 25.0))
    X = np.column_stack([np.ones_like(rx), rx, ry])
    cu = np.array([gu, 0.0, 0.0])
    cv = np.array([gv, 0.0, 0.0])
    w = wbase.copy()
    for _ in range(5):
        sw = np.sqrt(np.maximum(w, 1e-9))
        try:
            cu = np.linalg.lstsq(X * sw[:, None], u * sw, rcond=None)[0]
            cv = np.linalg.lstsq(X * sw[:, None], v * sw, rcond=None)[0]
        except Exception:
            break
        if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
            break
        res = np.hypot(X @ cu - u, X @ cv - v)
        med = max(float(np.median(res)), 0.04)
        w = wbase * np.minimum(1.0, 1.8 * med / (res + 1e-6))
    if (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv)) and
            abs(cu[0]) < 12.0 and abs(cv[0]) < 12.0):
        p[0] = cu[0]
        p[1] = cu[1] * _S
        p[2] = cu[2] * _S
        p[6] = cv[0]
        p[7] = cv[1] * _S
        p[8] = cv[2] * _S
    return p


def _lk_field(P, Q, p0):
    p = np.array(p0, float)
    ys = np.arange(20, 108, dtype=float)
    Y, X = np.meshgrid(ys, ys, indexing='ij')
    dx = X - _C
    dy = Y - _C
    R2 = (dx * dx + dy * dy).ravel()
    xn = (dx / _S).ravel()
    yn = (dy / _S).ravel()
    PHI = np.column_stack([np.ones_like(xn), xn, yn,
                           0.5 * xn * xn, xn * yn, 0.5 * yn * yn])

    scales = ((1.6, 5, 18.0), (0.65, 4, 15.0), (0.0, 4, 13.0))
    for sigb, niter, sigw in scales:
        if sigb > 0.0:
            Pb = nd.gaussian_filter(P, sigb, mode='nearest')
            Qb = nd.gaussian_filter(Q, sigb, mode='nearest')
        else:
            Pb, Qb = P, Q
        gyp, gxp = np.gradient(Pb)
        gyq, gxq = np.gradient(Qb)
        wspace = np.exp(-R2 / (2.0 * sigw * sigw)).reshape(X.shape)
        Qspl = None
        if sigb == 0.0:
            try:
                Qspl = nd.spline_filter(Qb, order=3, mode='nearest')
            except Exception:
                Qspl = None

        for _ in range(niter):
            if not np.all(np.isfinite(p)):
                return np.array(p0, float)
            U = (PHI @ p[0:6]).reshape(X.shape)
            V = (PHI @ p[6:12]).reshape(X.shape)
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
            gx = 0.5 * (gxp + gxqw)
            gy = 0.5 * (gyp + gyqw)
            r = Qw - Pb
            wbase = (wspace * inside).ravel()
            sel = wbase > 0.015
            if int(np.count_nonzero(sel)) < 120:
                break
            rr = r.ravel()[sel]
            ww = wbase[sel]
            sw = float(ww.sum())
            if not np.isfinite(sw) or sw < 1e-9:
                break
            mr = float(np.sum(ww * rr) / sw)
            rr = rr - mr
            rms = float(np.sqrt(np.sum(ww * rr * rr) / sw))
            if not np.isfinite(rms) or rms < 1e-9:
                break
            sc = max(rms, 1e-7)
            wrob = 1.0 / (1.0 + (rr / (2.6 * sc)) ** 2)
            w = ww * wrob
            Js = PHI[sel]
            gxs = gx.ravel()[sel]
            gys = gy.ravel()[sel]
            J = np.concatenate([gxs[:, None] * Js, gys[:, None] * Js], axis=1)
            try:
                H = J.T @ (J * w[:, None])
                rhs = J.T @ (w * rr)
                tr = float(np.trace(H)) / 12.0
                reg = max(1e-4 * tr, 1e-11)
                H += np.eye(12) * reg
                for k in (3, 4, 5, 9, 10, 11):
                    H[k, k] += 4.0 * reg
                dp = -np.linalg.solve(H, rhs)
            except Exception:
                break
            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[6] = np.clip(dp[6], -1.0, 1.0)
            for k in (1, 2, 7, 8):
                dp[k] = np.clip(dp[k], -0.8, 0.8)
            for k in (3, 4, 5, 9, 10, 11):
                dp[k] = np.clip(dp[k], -0.45, 0.45)
            p += dp
            if float(np.max(np.abs(dp))) < 8e-4:
                break
    return p


def _mean_field(p):
    f = 0.5 * 8.25 / (_S * _S)
    u = p[0] + f * (p[3] + p[5])
    v = p[6] + f * (p[9] + p[11])
    return float(u), float(v)


def _score_field(P, Q, p):
    ys = np.arange(40, 88, dtype=float)
    Y, X = np.meshgrid(ys, ys, indexing='ij')
    dx = X - _C
    dy = Y - _C
    r2 = dx * dx + dy * dy
    xn = (dx / _S).ravel()
    yn = (dy / _S).ravel()
    PHI = np.column_stack([np.ones_like(xn), xn, yn,
                           0.5 * xn * xn, xn * yn, 0.5 * yn * yn])
    U = (PHI @ p[0:6]).reshape(X.shape)
    V = (PHI @ p[6:12]).reshape(X.shape)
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


def _estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if G is None:
        G = np.zeros_like(A)
    G = np.asarray(G, float)

    D1 = A - G
    D2 = B - G
    counted = int(np.count_nonzero(A == G) + np.count_nonzero(B == G))
    if counted > 1200:
        return _sym_global(D1, D2)

    P = _hp(D1)
    Q = _hp(D2)

    gu, gv = _sym_global(D1, D2)
    samples = _patch_samples(P, Q)

    if len(samples) < 6:
        return gu, gv

    S = np.asarray(samples, float)
    mu = float(np.median(S[:, 2]))
    mv = float(np.median(S[:, 3]))
    dev = np.hypot(S[:, 2] - mu, S[:, 3] - mv)
    rad = float(np.median(dev))
    q75 = float(np.percentile(dev, 75))
    cen_mask = (S[:, 0] * S[:, 0] + S[:, 1] * S[:, 1]) <= 18.5 * 18.5
    cdev = 0.0
    if int(np.count_nonzero(cen_mask)) >= 2:
        Cc = S[cen_mask]
        cdev = float(np.median(np.hypot(Cc[:, 2] - gu, Cc[:, 3] - gv)))

    hetero = (rad > 0.72) or (q75 > 1.05) or (cdev > 0.90)
    if not hetero:
        return gu, gv

    p_init = _fit_init(samples, gu, gv)
    try:
        p_fin = _lk_field(P, Q, p_init)
    except Exception:
        p_fin = p_init.copy()

    p_glob = np.zeros(12, float)
    p_glob[0], p_glob[6] = gu, gv

    candidates = [p_init, p_fin, p_glob]
    best = None
    best_sc = -3.0
    for p in candidates:
        if not np.all(np.isfinite(p)):
            continue
        sc = _score_field(P, Q, p)
        if np.isfinite(sc) and sc > best_sc:
            best_sc = sc
            best = p
    if best is None:
        return gu, gv

    u, v = _mean_field(best)
    if not (np.isfinite(u) and np.isfinite(v)):
        return gu, gv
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
        if G is None:
            G = np.zeros_like(A)
        G = np.asarray(G, float)
        u, v = _sym_global(A - G, B - G)
        if np.isfinite(u) and np.isfinite(v):
            return float(u), float(v)
    except Exception:
        pass
    return 0.0, 0.0
