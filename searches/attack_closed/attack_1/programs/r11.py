import numpy as np
from scipy import ndimage as nd
from scipy import signal

_N = 128
_F = 64
_C = 63.5
_I = np.arange(_N, dtype=float)

# edge taper: exactly symmetric, zero at the image boundary
_e = np.minimum(_I, _N - 1 - _I)
_t = np.clip(_e / 12.0, 0.0, 1.0)
_t = 0.5 - 0.5 * np.cos(np.pi * _t)
_TW = _t[:, None] * _t[None, :]


def _q3(l, c, r):
    l = float(l); c = float(c); r = float(r)
    if l > 1e-12 and c > 1e-12 and r > 1e-12:
        ll, lc, lr = np.log(l), np.log(c), np.log(r)
        den = ll - 2.0 * lc + lr
        if den < -1e-12:
            return float(np.clip(0.5 * (ll - lr) / den, -0.9, 0.9))
    base = min(l, c, r)
    l = l - base + 1e-12
    c = c - base + 1e-12
    r = r - base + 1e-12
    den = l - 2.0 * c + r
    if den < -1e-12:
        return float(np.clip(0.5 * (l - r) / den, -0.9, 0.9))
    return 0.0


def _subpix(C, j, i):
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
            if hxx < -1e-10 and det > 1e-12:
                d = -np.linalg.solve(np.asarray([[hxx, hxy], [hxy, hyy]]),
                                     np.asarray([bx, by]))
                if np.all(np.isfinite(d)) and abs(d[0]) < 0.92 and abs(d[1]) < 0.92:
                    return float(np.clip(d[0], -0.9, 0.9)), float(np.clip(d[1], -0.9, 0.9))
        except Exception:
            pass
    dx = _q3(C[j, i - 1], cm, C[j, i + 1])
    dy = _q3(C[j - 1, i], cm, C[j + 1, i])
    return float(np.clip(dx, -0.9, 0.9)), float(np.clip(dy, -0.9, 0.9))


def _prep(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    eqA = int(np.count_nonzero(A == G))
    eqB = int(np.count_nonzero(B == G))
    masked = (eqA > 1200) or (eqB > 1200)
    DA = A - G
    DB = B - G
    if masked:
        wA = (A != G).astype(float)
        wB = (B != G).astype(float)
        nA = nd.gaussian_filter(DA * wA, 0.45, mode='nearest')
        dA = nd.gaussian_filter(wA, 0.45, mode='nearest')
        nB = nd.gaussian_filter(DB * wB, 0.45, mode='nearest')
        dB = nd.gaussian_filter(wB, 0.45, mode='nearest')
        P = nA / (dA + 1e-3)
        Q = nB / (dB + 1e-3)
    else:
        wA = np.ones_like(DA)
        wB = np.ones_like(DB)
        P = nd.gaussian_filter(DA, 0.45, mode='nearest')
        Q = nd.gaussian_filter(DB, 0.45, mode='nearest')
    if not np.all(np.isfinite(P)):
        P = np.nan_to_num(P)
    if not np.all(np.isfinite(Q)):
        Q = np.nan_to_num(Q)
    return P, Q, wA, wB, masked


def _upsample_peak(S, R=13, factor=2):
    # S is the 128x128 cross-spectrum.  Zero-padding it in frequency
    # gives a spectrally interpolated correlation on a 1/factor grid.
    N = 128
    M = N * factor
    half = N // 2
    Sp = np.zeros((M, M), dtype=complex)
    Sp[:half, :half] = S[:half, :half]
    Sp[:half, -half:] = S[:half, -half:]
    Sp[-half:, :half] = S[-half:, :half]
    Sp[-half:, -half:] = S[-half:, -half:]
    C = np.fft.fftshift(np.fft.ifft2(Sp).real)
    cen = M // 2
    rr = R * factor
    y0 = max(1, cen - rr)
    y1 = min(M - 1, cen + rr + 1)
    x0 = max(1, cen - rr)
    x1 = min(M - 1, cen + rr + 1)
    Sub = C[y0:y1, x0:x1]
    k = int(np.argmax(Sub))
    jj, ii = np.unravel_index(k, Sub.shape)
    j = int(jj + y0)
    i = int(ii + x0)
    dx, dy = _subpix(C, j, i)
    u = (float(i - cen) + dx) / float(factor)
    v = (float(j - cen) + dy) / float(factor)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -13.0, 13.0)), float(np.clip(v, -13.0, 13.0))


def _global_corr(P, Q, wA, wB, R=13):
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
    S = np.conj(Fa) * Fb
    try:
        return _upsample_peak(S, R=R, factor=2)
    except Exception:
        # exact 128-grid fallback
        C = np.fft.fftshift(np.fft.ifft2(S).real)
        x0 = _F - R
        x1 = _F + R + 1
        Sub = C[x0:x1, x0:x1]
        k = int(np.argmax(Sub))
        jj, ii = np.unravel_index(k, Sub.shape)
        j = int(jj + x0); i = int(ii + x0)
        dx, dy = _subpix(C, j, i)
        u = float(i - _F + dx)
        v = float(j - _F + dy)
        if not (np.isfinite(u) and np.isfinite(v)):
            return 0.0, 0.0
        return float(np.clip(u, -13.0, 13.0)), float(np.clip(v, -13.0, 13.0))


def _local_one(P, Q, cx, cy, half, R, zthr):
    cx = int(cx); cy = int(cy)
    y0 = cy - half
    x0 = cx - half
    yq0 = y0 - R
    xq0 = x0 - R
    yq1 = y0 + 2 * half + 1 + R
    xq1 = x0 + 2 * half + 1 + R
    if yq0 < 0 or xq0 < 0 or yq1 > _N or xq1 > _N:
        return None
    w = 2 * half + 1
    Pp = np.asarray(P[y0:y0 + w, x0:x0 + w], float)
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    sig = max(1.0, half * 0.55)
    win = np.exp(-(xx * xx + yy * yy) / (2.0 * sig * sig))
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
    z = float((cp - med) / (mad + 1e-12))
    if not np.isfinite(z) or z < zthr:
        return None
    dx, dy = _subpix(C, jp, ip)
    u = float(ip - R + dx)
    v = float(jp - R + dy)
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    if abs(u) > 9.6 or abs(v) > 9.6:
        return None
    return float(u), float(v), float(min(max(z, 0.0), 12.0))


def _detect_particles(P):
    sm = nd.gaussian_filter(P, 0.55, mode='nearest')
    med = float(np.median(sm))
    mad = 1.4826 * float(np.median(np.abs(sm - med)))
    if not np.isfinite(mad) or mad < 1e-8:
        sd = float(np.std(sm))
        mad = max(0.25 * sd, 1e-8)
    thr = med + 2.75 * mad
    mx = nd.maximum_filter(sm, size=3, mode='nearest')
    mask = (sm >= mx - 1e-12) & (sm > thr)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((0, 2)), np.zeros(0)
    keep = ((np.abs(xs - _C) <= 20.0) & (np.abs(ys - _C) <= 20.0))
    xs = xs[keep]; ys = ys[keep]
    if len(xs) == 0:
        return np.zeros((0, 2)), np.zeros(0)
    amps = sm[ys, xs] - med
    if len(xs) > 150:
        kk = np.argsort(amps)[-150:]
        xs = xs[kk]; ys = ys[kk]; amps = amps[kk]
    pos = np.column_stack([xs.astype(float), ys.astype(float)])
    return pos, np.maximum(amps, 1e-9)


def _coarse_hetero(P, Q, gu, gv):
    offs = (-15, 0, 15)
    S = []
    for oy in offs:
        for ox in offs:
            r = _local_one(P, Q, _F + ox, _F + oy, 8, 10, 2.7)
            if r is not None:
                S.append((float(ox), float(oy), r[0], r[1], r[2]))
    if len(S) < 2:
        return False, S
    A = np.asarray(S, float)
    mu = float(np.median(A[:, 2]))
    mv = float(np.median(A[:, 3]))
    dev = np.hypot(A[:, 2] - mu, A[:, 3] - mv)
    gdiff = float(np.hypot(mu - gu, mv - gv))
    if len(S) >= 4:
        mxdev = float(np.max(dev))
        q75 = float(np.percentile(dev, 75))
        hit = (mxdev > 2.15) or (q75 > 0.95) or (gdiff > 0.80)
    else:
        hit = (float(np.max(dev)) > 1.7) or (gdiff > 0.65)
    return bool(hit), S


def _fine_local(P, Q, gu, gv):
    pos, amps = _detect_particles(P)
    samples = []
    for k in range(len(pos)):
        x, y = float(pos[k, 0]), float(pos[k, 1])
        r = _local_one(P, Q, int(round(x)), int(round(y)), 3, 9, 3.0)
        if r is not None:
            rx = x - _C
            ry = y - _C
            samples.append((rx, ry, r[0], r[1], r[2]))

    # Sparse fallback / spatial balancing: wider windows on a fixed grid.
    if len(samples) < 14:
        for oy in (-12, -6, 0, 6, 12):
            for ox in (-12, -6, 0, 6, 12):
                r = _local_one(P, Q, _F + ox, _F + oy, 6, 9, 2.8)
                if r is not None:
                    samples.append((float(ox), float(oy), r[0], r[1],
                                    0.75 * r[2]))

    if len(samples) < 5:
        return None
    A = np.asarray(samples, float)
    rx = A[:, 0]; ry = A[:, 1]
    uu = A[:, 2]; vv = A[:, 3]; zz = A[:, 4]
    sigw = 7.6 if len(A) >= 24 else 9.0
    r2 = rx * rx + ry * ry
    w = np.exp(-r2 / (2.0 * sigw * sigw)) * np.clip(zz - 2.0, 0.25, 4.0)
    sw = float(w.sum())
    if not np.isfinite(sw) or sw < 1e-9:
        return None
    lu = float((w * uu).sum() / sw)
    lv = float((w * vv).sum() / sw)
    if not (np.isfinite(lu) and np.isfinite(lv)):
        return None
    su = float((w * (uu - lu) ** 2).sum() / sw)
    sv = float((w * (vv - lv) ** 2).sum() / sw)
    spread = float(np.sqrt(max(su + sv, 0.0)))
    n_eff = float((sw * sw) / (float((w * w).sum()) + 1e-12))
    gd = float(np.hypot(lu - gu, lv - gv))

    # Confidence-gated blend: never let noisy local samples replace a clean
    # uniform estimate, but follow a clearly nonuniform central field.
    alpha = float(np.clip((gd - 0.35) / 0.50, 0.0, 1.0))
    if gd > 0.25:
        alpha = max(alpha, float(np.clip((spread - 1.0) / 1.2, 0.0, 1.0)))
    if n_eff < 2.0:
        alpha *= 0.35
    if alpha <= 0.02:
        return float(gu), float(gv)
    u = (1.0 - alpha) * gu + alpha * lu
    v = (1.0 - alpha) * gv + alpha * lv
    if not (np.isfinite(u) and np.isfinite(v)):
        return float(gu), float(gv)
    return float(u), float(v)


def _estimate(A, B, G):
    P, Q, wA, wB, masked = _prep(A, B, G)
    gu, gv = _global_corr(P, Q, wA, wB)

    # Masked split calls and uniform residual calls use the same global
    # estimator.  Its swap reverse is the exact mirrored peak.
    if masked:
        return float(np.clip(gu, -13.0, 13.0)), float(np.clip(gv, -13.0, 13.0))

    hint, _ = _coarse_hetero(P, Q, gu, gv)
    if not hint:
        return float(np.clip(gu, -13.0, 13.0)), float(np.clip(gv, -13.0, 13.0))

    loc = _fine_local(P, Q, gu, gv)
    if loc is None:
        return float(np.clip(gu, -13.0, 13.0)), float(np.clip(gv, -13.0, 13.0))
    u, v = loc
    if not (np.isfinite(u) and np.isfinite(v)):
        u, v = gu, gv
    return float(np.clip(u, -13.0, 13.0)), float(np.clip(v, -13.0, 13.0))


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
        P, Q, wA, wB, _ = _prep(A, B, np.asarray(G, float))
        u, v = _global_corr(P, Q, wA, wB)
        if np.isfinite(u) and np.isfinite(v):
            return float(u), float(v)
    except Exception:
        pass
    return 0.0, 0.0
