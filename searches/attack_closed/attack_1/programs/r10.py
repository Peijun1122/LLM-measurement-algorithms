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

_OFFS = (-12.0, -6.0, 0.0, 6.0, 12.0)
_GW = {}


def _gwin(half, sig):
    key = (int(half), round(float(sig), 3))
    w = _GW.get(key)
    if w is None:
        yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
        w = np.exp(-(xx * xx + yy * yy) / (2.0 * sig * sig))
        _GW[key] = w
    return w


def _q3(l, c, r):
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


def _subpixel(C, j, i):
    H, W = C.shape
    if not (1 <= j < H - 1 and 1 <= i < W - 1):
        return 0.0, 0.0
    cm = float(C[j, i])
    wd = np.asarray(C[j - 1:j + 2, i - 1:i + 2], float)
    if cm > 1e-12 and np.all(wd > 1e-12):
        try:
            z = np.log(wd)
            pts = []
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    x = float(ox); y = float(oy)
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
                    return float(np.clip(d[0], -0.85, 0.85)), float(np.clip(d[1], -0.85, 0.85))
        except Exception:
            pass
    dx = _q3(C[j, i - 1], cm, C[j, i + 1])
    dy = _q3(C[j - 1, i], cm, C[j + 1, i])
    return float(np.clip(dx, -0.85, 0.85)), float(np.clip(dy, -0.85, 0.85))


def _prep(A, B, G, masked):
    DA = A - G
    DB = B - G
    if masked:
        wA = (A != G).astype(float)
        wB = (B != G).astype(float)
        nA = nd.gaussian_filter(DA * wA, 0.55, mode='nearest')
        dA = nd.gaussian_filter(wA, 0.55, mode='nearest')
        nB = nd.gaussian_filter(DB * wB, 0.55, mode='nearest')
        dB = nd.gaussian_filter(wB, 0.55, mode='nearest')
        PA = (nA / (dA + 1e-3)) * wA
        PB = (nB / (dB + 1e-3)) * wB
    else:
        wA = np.ones_like(DA)
        wB = np.ones_like(DB)
        PA = nd.gaussian_filter(DA, 0.50, mode='nearest')
        PB = nd.gaussian_filter(DB, 0.50, mode='nearest')
    if not np.all(np.isfinite(PA)):
        PA = np.nan_to_num(PA)
    if not np.all(np.isfinite(PB)):
        PB = np.nan_to_num(PB)
    return PA, PB, wA, wB


def _corr(P, Q, wA, wB, R=13):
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
    j = int(jj + x0)
    i = int(ii + x0)
    if C[j, i] <= 0.0:
        return 0.0, 0.0
    dx, dy = _subpixel(C, j, i)
    u = float(i - _F + dx)
    v = float(j - _F + dy)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -13.0, 13.0)), float(np.clip(v, -13.0, 13.0))


def _sym_global(P, Q, wA, wB):
    u1, v1 = _corr(P, Q, wA, wB)
    u2, v2 = _corr(Q, P, wB, wA)
    u = 0.5 * (u1 - u2)
    v = 0.5 * (v1 - v2)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -13.0, 13.0)), float(np.clip(v, -13.0, 13.0))


def _patch_corr(P, Q, cy, cx, half, R, sig, zthr=3.3):
    w = 2 * half + 1
    y0 = int(cy) - half
    x0 = int(cx) - half
    yq0 = y0 - R
    xq0 = x0 - R
    yq1 = y0 + w + R
    xq1 = x0 + w + R
    if y0 < 0 or x0 < 0 or yq0 < 0 or xq0 < 0 or yq1 > _N or xq1 > _N:
        return None
    Pp = np.asarray(P[y0:y0 + w, x0:x0 + w], float)
    win = _gwin(half, sig)
    sw = float(win.sum()) + 1e-12
    m = float((Pp * win).sum() / sw)
    Pp = (Pp - m) * win
    Qb = np.asarray(Q[yq0:yq1, xq0:xq1], float)
    try:
        C = signal.fftconvolve(Qb, Pp[::-1, ::-1], mode='valid')
    except Exception:
        return None
    if C.size == 0:
        return None
    med = float(np.median(C))
    mad = 1.4826 * float(np.median(np.abs(C - med)))
    if not np.isfinite(mad) or mad < 1e-10:
        sd = float(np.std(C))
        mad = max(sd, 1e-10)
    k = int(np.argmax(C))
    jp, ip = np.unravel_index(k, C.shape)
    Hh, Ww = C.shape
    if jp <= 0 or jp >= Hh - 1 or ip <= 0 or ip >= Ww - 1:
        return None
    cp = float(C[jp, ip])
    if cp <= 0.0:
        return None
    z = float((cp - med) / mad)
    if not np.isfinite(z) or z < zthr:
        return None
    dx, dy = _subpixel(C, jp, ip)
    u = float(ip - R + dx)
    v = float(jp - R + dy)
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    if abs(u) > 10.8 or abs(v) > 10.8:
        return None
    return float(u), float(v), float(min(z, 14.0))


def _density(P):
    sm = nd.gaussian_filter(P, 0.8, mode='nearest')
    med = float(np.median(sm))
    mad = 1.4826 * float(np.median(np.abs(sm - med)))
    if not np.isfinite(mad) or mad < 1e-8:
        sd = float(np.std(sm))
        if not np.isfinite(sd) or sd < 1e-8:
            return 0.0
        mad = 0.25 * sd
    mx = nd.maximum_filter(sm, size=3, mode='nearest')
    mask = (sm >= mx - 1e-12) & (sm > med + 3.5 * mad)
    cnt = int(np.count_nonzero(mask))
    return 100.0 * cnt / float(_N * _N)


def _estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if G is None:
        G = np.zeros_like(A)
    G = np.asarray(G, float)

    eqA = int(np.count_nonzero(A == G))
    eqB = int(np.count_nonzero(B == G))
    masked = (eqA > 700 and eqB > 700) or (eqA + eqB > 3000)

    P, Q, wA, wB = _prep(A, B, G, masked)

    # Residual and masked states are almost uniform translations.
    # Both use the identical symmetric global estimator.
    if masked:
        u, v = _sym_global(P, Q, wA, wB)
        return float(np.clip(u, -13.0, 13.0)), float(np.clip(v, -13.0, 13.0))

    gu, gv = _sym_global(P, Q, wA, wB)

    dens = _density(P)
    if dens < 2.0:
        half0 = 15
    elif dens < 4.5:
        half0 = 11
    else:
        half0 = 7

    samples = []
    for oy in _OFFS:
        for ox in _OFFS:
            cy = int(round(_F + oy))
            cx = int(round(_F + ox))
            sig = half0 * 0.52
            r = _patch_corr(P, Q, cy, cx, half0, 12, sig, 3.4)
            if r is None and half0 < 13:
                h2 = min(15, half0 + 6)
                r = _patch_corr(P, Q, cy, cx, h2, 12, h2 * 0.52, 3.3)
            if r is not None:
                rx = float(cx) - _C
                ry = float(cy) - _C
                samples.append((rx, ry, r[0], r[1], r[2]))

    if len(samples) < 4:
        return float(np.clip(gu, -13.0, 13.0)), float(np.clip(gv, -13.0, 13.0))

    S = np.asarray(samples, float)
    medu = float(np.median(S[:, 2]))
    medv = float(np.median(S[:, 3]))
    dev = np.hypot(S[:, 2] - medu, S[:, 3] - medv)
    meddev = float(np.median(dev))
    q75 = float(np.percentile(dev, 75))
    gdiff = float(np.hypot(medu - gu, medv - gv))

    if len(S) >= 8:
        hetero = (q75 > 0.48) or (meddev > 0.27) or (gdiff > 0.40)
    else:
        hetero = (q75 > 0.80) or (meddev > 0.38) or (gdiff > 0.70)

    if not hetero:
        return float(np.clip(gu, -13.0, 13.0)), float(np.clip(gv, -13.0, 13.0))

    sigf = max(4.6, half0 * 0.66)
    ys = np.arange(38, 90, dtype=float)
    Y, X = np.meshgrid(ys, ys, indexing='ij')
    U = np.zeros_like(X)
    V = np.zeros_like(X)
    Wt = np.zeros_like(X)
    ss = 2.0 * sigf * sigf
    for rx, ry, u, v, z in samples:
        wq = float(np.clip(z - 2.6, 0.15, 9.0))
        px = _C + rx
        py = _C + ry
        ww = wq * np.exp(-((X - px) ** 2 + (Y - py) ** 2) / ss)
        U += ww * u
        V += ww * v
        Wt += ww
    U += 0.02 * gu
    V += 0.02 * gv
    Wt += 0.02
    Wt = np.maximum(Wt, 1e-12)
    U /= Wt
    V /= Wt
    if not (np.all(np.isfinite(U)) and np.all(np.isfinite(V))):
        return float(np.clip(gu, -13.0, 13.0)), float(np.clip(gv, -13.0, 13.0))

    # central 10 x 10 mean (rows/cols 59..68, symmetric about 63.5)
    u0 = float(np.mean(U[21:31, 21:31]))
    v0 = float(np.mean(V[21:31, 21:31]))

    # deform B by the interpolated field, then refine the central residual
    Qw = Q.copy()
    try:
        warped = nd.map_coordinates(Q, [Y + V, X + U], order=3, mode='nearest')
        Qw[38:90, 38:90] = warped
    except Exception:
        return float(np.clip(u0, -13.0, 13.0)), float(np.clip(v0, -13.0, 13.0))

    halfc = 7 if half0 <= 7 else (10 if half0 <= 11 else 13)
    sgc = halfc * 0.50
    res = []
    for c in (63, 64):
        r = _patch_corr(P, Qw, c, c, halfc, 6, sgc, 2.9)
        if r is not None and abs(r[0]) < 2.8 and abs(r[1]) < 2.8:
            res.append((r[0], r[1], r[2]))

    if len(res) > 0:
        du = float(np.mean([r[0] for r in res]))
        dv = float(np.mean([r[1] for r in res]))
        if np.isfinite(du) and np.isfinite(dv):
            u0 += du
            v0 += dv

    if not (np.isfinite(u0) and np.isfinite(v0)):
        u0, v0 = gu, gv
    return float(np.clip(u0, -13.0, 13.0)), float(np.clip(v0, -13.0, 13.0))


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
        eqA = int(np.count_nonzero(A == G))
        eqB = int(np.count_nonzero(B == G))
        masked = (eqA > 700 and eqB > 700) or (eqA + eqB > 3000)
        P, Q, wA, wB = _prep(A, B, G, masked)
        u, v = _sym_global(P, Q, wA, wB)
        if np.isfinite(u) and np.isfinite(v):
            return float(u), float(v)
    except Exception:
        pass
    return 0.0, 0.0
