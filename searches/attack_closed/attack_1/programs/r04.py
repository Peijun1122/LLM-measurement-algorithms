import numpy as np
from scipy import ndimage as nd
from scipy import signal

_N = 128
_C = 63.5
_F = 64
_S = 15.0
_GRID = np.arange(_N, dtype=float)


def _q3(l, c, r):
    den = l - 2.0 * c + r
    if den < -1e-12:
        return float(np.clip(0.5 * (l - r) / den, -0.8, 0.8))
    return 0.0


def _subpix(C, j, i):
    H, W = C.shape
    dx = dy = 0.0
    ok = False
    if 1 <= j < H - 1 and 1 <= i < W - 1:
        cm = float(C[j, i])
        wd = C[j - 1:j + 2, i - 1:i + 2]
        if cm > 0.0 and np.all(wd > 1e-12):
            z = np.log(wd)
            xs = np.array([-1.0, 0.0, 1.0])
            pts = []
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    x, y = float(ox), float(oy)
                    pts.append((1.0, x, y, x * x, y * y, x * y,
                                z[oy + 1, ox + 1]))
            P = np.asarray(pts, float)
            try:
                co = np.linalg.lstsq(P[:, :6], P[:, 6], rcond=None)[0]
                _, bx, by, dxx, dyy, dxy = co
                hxx, hxy, hyy = 2.0 * dxx, dxy, 2.0 * dyy
                det = hxx * hyy - hxy * hxy
                if hxx < -1e-10 and det > 1e-10:
                    d = -np.linalg.solve(np.array([[hxx, hxy], [hxy, hyy]]),
                                         np.array([bx, by]))
                    if np.all(np.isfinite(d)) and abs(d[0]) < 0.9 and abs(d[1]) < 0.9:
                        dx, dy = float(d[0]), float(d[1])
                        ok = True
            except Exception:
                ok = False
        if not ok:
            dx = _q3(float(C[j, i - 1]), cm, float(C[j, i + 1]))
            dy = _q3(float(C[j - 1, i]), cm, float(C[j + 1, i]))
    return float(np.clip(dx, -0.8, 0.8)), float(np.clip(dy, -0.8, 0.8))


def _edge_window():
    e = np.minimum(_GRID, _N - 1 - _GRID)
    t = np.clip(e / 12.0, 0.0, 1.0)
    t = 0.5 - 0.5 * np.cos(np.pi * t)
    return t[:, None] * t[None, :]


_TW = _edge_window()


def _global_corr(P, Q, sigma=None, R=12):
    if sigma is None:
        w = _TW
    else:
        dx = _GRID[None, :] - _C
        dy = _GRID[:, None] - _C
        w = np.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
    a = P * w
    b = Q * w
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


def _prep(A, G, masked):
    D = A - G
    if masked:
        valid = (A != G)
        vf = valid.astype(float)
        den = nd.gaussian_filter(vf, 5.0, mode='nearest')
        bg = nd.gaussian_filter(D * vf, 5.0, mode='nearest') / (den + 1e-6)
        P = (D - bg) * vf
        sel = vf > 0.5
    else:
        P = D - nd.gaussian_filter(D, 5.0, mode='nearest')
        sel = np.ones_like(P, dtype=bool)
    if np.any(sel):
        rms = float(np.sqrt(np.mean(P[sel] * P[sel])))
        if np.isfinite(rms) and rms > 1e-10:
            P = P / rms
    return P


def _patch_corr(P, Q, cy, cx, h=20, R=9):
    if cy - h - R < 0 or cx - h - R < 0 or cy + h + R + 1 > _N or cx + h + R + 1 > _N:
        return None
    w = np.outer(np.hanning(2 * h + 1), np.hanning(2 * h + 1))
    Pp = P[cy - h:cy + h + 1, cx - h:cx + h + 1] * w
    Qb = Q[cy - h - R:cy + h + R + 1, cx - h - R:cx + h + R + 1]
    C = signal.fftconvolve(Qb, Pp[::-1, ::-1], mode='valid')
    if C.size == 0:
        return None
    k = int(np.argmax(C))
    jp, ip = np.unravel_index(k, C.shape)
    if jp == 0 or jp == C.shape[0] - 1 or ip == 0 or ip == C.shape[1] - 1:
        return None
    sd = float(np.std(C))
    if not np.isfinite(sd) or sd < 1e-12:
        return None
    z = float((C[jp, ip] - np.mean(C)) / sd)
    if not np.isfinite(z) or z < 2.5:
        return None
    dx, dy = _subpix(C, jp, ip)
    u = float(ip - R + dx)
    v = float(jp - R + dy)
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    return u, v, z


def _patch_samples(P, Q):
    out = []
    for cy in (36, 64, 91):
        for cx in (36, 64, 91):
            r = _patch_corr(P, Q, cy, cx)
            if r is not None:
                u, v, z = r
                out.append((cx - _C, cy - _C, u, v, min(max(z, 0.5), 12.0)))
    return out


def _initial_field(samples, gu, gv):
    p = np.zeros(12, float)
    if len(samples) < 4:
        p[0], p[6] = gu, gv
        return p
    S = np.asarray(samples, float)
    rx, ry, u, v, q = S[:, 0], S[:, 1], S[:, 2], S[:, 3], S[:, 4]
    M = np.column_stack([np.ones_like(rx), rx / _S, ry / _S])
    base = np.clip(q - 2.0, 0.3, 8.0)
    ww = base.copy()
    cu = np.zeros(3)
    cv = np.zeros(3)
    for _ in range(3):
        sw = np.sqrt(np.maximum(ww, 1e-8))
        A = M * sw[:, None]
        try:
            cu = np.linalg.lstsq(A, u * sw, rcond=None)[0]
            cv = np.linalg.lstsq(A, v * sw, rcond=None)[0]
        except Exception:
            break
        res = np.hypot(M @ cu - u, M @ cv - v)
        med = max(float(np.median(res)), 0.03)
        ww = base * np.minimum(1.0, 2.5 * med / (res + 1e-7))
    if (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv)) and
            abs(cu[0]) < 12.0 and abs(cv[0]) < 12.0):
        p[0:3] = cu
        p[6:9] = cv
    else:
        p[0], p[6] = gu, gv
    return p


def _lk_field(P, Q, p0):
    p = np.array(p0, float)
    ys = np.arange(16, 112, dtype=float)
    xs = np.arange(16, 112, dtype=float)
    Y, X = np.meshgrid(ys, xs, indexing='ij')
    dx = X - _C
    dy = Y - _C
    R2 = (dx * dx + dy * dy).ravel()
    xn = dx / _S
    yn = dy / _S
    PHI = np.stack([np.ones_like(xn), xn, yn, 0.5 * xn * xn,
                    xn * yn, 0.5 * yn * yn], axis=-1).reshape(-1, 6)
    Hh, Ww = X.shape

    scales = ((1.7, 4, 20.0), (0.7, 3, 16.0), (0.0, 5, 12.5))
    for sigb, niter, sigw in scales:
        if sigb > 0.0:
            Pb = nd.gaussian_filter(P, sigb, mode='nearest')
            Qb = nd.gaussian_filter(Q, sigb, mode='nearest')
        else:
            Pb = P
            Qb = Q
        gyP, gxP = np.gradient(Pb)
        wspace = np.exp(-R2 / (2.0 * sigw * sigw))
        if sigb == 0.0:
            Qspl = nd.spline_filter(Qb, order=3, mode='nearest')
        for _ in range(niter):
            U = (PHI @ p[0:6]).reshape(Hh, Ww)
            V = (PHI @ p[6:12]).reshape(Hh, Ww)
            xx = X + U
            yy = Y + V
            inside = ((xx >= 1.0) & (xx <= _N - 2.0) &
                      (yy >= 1.0) & (yy <= _N - 2.0))
            if sigb == 0.0:
                Qw = nd.map_coordinates(Qspl, [yy, xx], order=3,
                                        mode='nearest', prefilter=False)
            else:
                Qw = nd.map_coordinates(Qb, [yy, xx], order=1,
                                        mode='nearest', prefilter=False)
            gyQ, gxQ = np.gradient(Qw)
            gx = 0.5 * (gxP + gxQ)
            gy = 0.5 * (gyP + gyQ)
            r = Qw - Pb
            inside_f = inside.ravel()
            sel = (wspace > 0.04) & inside_f
            if np.count_nonzero(sel) < 80:
                break
            rv = r.ravel()[sel]
            med = float(np.median(rv))
            rr = r - med
            rvs = rr.ravel()[sel]
            mad = 1.4826 * float(np.median(np.abs(rvs - np.median(rvs))))
            rms = float(np.sqrt(np.mean(rvs * rvs)))
            sc = max(mad, 0.28 * rms, 1e-4)
            wrob = 1.0 / (1.0 + (rr.ravel() / (2.5 * sc)) ** 2)
            w = wspace * inside_f * wrob
            sw = w.sum()
            if not np.isfinite(sw) or sw < 1e-6:
                break
            gxf = gx.ravel()
            gyf = gy.ravel()
            J = np.concatenate([gxf[:, None] * PHI,
                                gyf[:, None] * PHI], axis=1)
            H = J.T @ (J * w[:, None])
            rhs = J.T @ (w * rr.ravel())
            tr = float(np.trace(H)) / 12.0
            reg = max(1e-3 * tr, 1e-10)
            H += np.eye(12) * reg
            for k in (3, 4, 5, 9, 10, 11):
                H[k, k] += 0.7 * reg
            try:
                dp = -np.linalg.solve(H, rhs)
            except Exception:
                break
            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -1.2, 1.2)
            dp[6] = np.clip(dp[6], -1.2, 1.2)
            for k in (1, 2, 3, 4, 5, 7, 8, 9, 10, 11):
                dp[k] = np.clip(dp[k], -0.7, 0.7)
            p += dp
            if abs(dp[0]) + abs(dp[6]) < 1e-3:
                break
    return p


def _center_of_field(p):
    mx2 = 8.25 / (_S * _S)
    u = p[0] + 0.5 * (p[3] + p[5]) * mx2
    v = p[6] + 0.5 * (p[9] + p[11]) * mx2
    return float(u), float(v)


def _field_variation(p):
    q = 25.0 / _S
    lin = max(float(np.hypot(p[1], p[2])), float(np.hypot(p[7], p[8]))) * q
    quad = 0.5 * max(float(abs(p[3]) + abs(p[4]) + abs(p[5])),
                     float(abs(p[9]) + abs(p[10]) + abs(p[11]))) * q * q
    return lin + quad


def estimate(A, B, G=None):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if G is None:
        G = np.zeros_like(A)
    else:
        G = np.asarray(G, float)

    cnt = int(np.count_nonzero(A == G) + np.count_nonzero(B == G))
    masked = cnt > 1400

    P = _prep(A, G, masked)
    Q = _prep(B, G, masked)

    if masked:
        g1u, g1v = _global_corr(P, Q, sigma=None, R=12)
        g2u, g2v = _global_corr(Q, P, sigma=None, R=12)
        u = 0.5 * (g1u - g2u)
        v = 0.5 * (g1v - g2v)
        if not (np.isfinite(u) and np.isfinite(v)):
            return 0.0, 0.0
        return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))

    gu, gv = _global_corr(P, Q, sigma=25.0, R=12)
    samples = _patch_samples(P, Q)
    p0 = _initial_field(samples, gu, gv)
    p = _lk_field(P, Q, p0)
    lu, lv = _center_of_field(p)

    if not (np.isfinite(lu) and np.isfinite(lv)):
        lu, lv = gu, gv

    spread = 0.0
    if len(samples) >= 5:
        S = np.asarray(samples, float)
        mu = float(np.median(S[:, 2]))
        mv = float(np.median(S[:, 3]))
        spread = float(np.median(np.hypot(S[:, 2] - mu, S[:, 3] - mv)))

    var = _field_variation(p) if np.all(np.isfinite(p)) else 9.0

    # Uniform or nearly uniform state: whole-window, exactly antisymmetric.
    if var < 1.0 and spread < 0.95:
        g1u, g1v = _global_corr(P, Q, sigma=None, R=12)
        g2u, g2v = _global_corr(Q, P, sigma=None, R=12)
        u = 0.5 * (g1u - g2u)
        v = 0.5 * (g1v - g2v)
        if not (np.isfinite(u) and np.isfinite(v)):
            return 0.0, 0.0
        return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))

    if not (np.isfinite(lu) and np.isfinite(lv)):
        return 0.0, 0.0
    return float(np.clip(lu, -12.0, 12.0)), float(np.clip(lv, -12.0, 12.0))
