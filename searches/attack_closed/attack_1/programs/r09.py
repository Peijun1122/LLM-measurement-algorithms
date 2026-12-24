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
_OFF1 = (-28, -14, 0, 14, 28)
_OFF2 = (-8, -4, 0, 4, 8)
_OFF3 = (-4, 0, 4)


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
    return dx, dy


def _corr(P, Q, wA, wB, R=14):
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
    S = C[x0:x1, x0:x1]
    k = int(np.argmax(S))
    jj, ii = np.unravel_index(k, S.shape)
    j = jj + x0
    i = ii + x0
    dx, dy = _subpix(C, j, i)
    u = float(i - _F + dx)
    v = float(j - _F + dy)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -14.0, 14.0)), float(np.clip(v, -14.0, 14.0))


def _sym_global(P, Q, wA, wB):
    u1, v1 = _corr(P, Q, wA, wB)
    u2, v2 = _corr(Q, P, wB, wA)
    u = 0.5 * (u1 - u2)
    v = 0.5 * (v1 - v2)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(u), float(v)


_GW = {}
def _gauss_win(half, sig):
    key = (half, round(float(sig), 3))
    if key not in _GW:
        yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
        w = np.exp(-(xx * xx + yy * yy) / (2.0 * sig * sig))
        _GW[key] = w
    return _GW[key]


def _patch(P, Q, cy, cx, half, R, sig, zthr):
    w = 2 * half + 1
    y0 = cy - half
    x0 = cx - half
    yq0 = y0 - R
    xq0 = x0 - R
    yq1 = y0 + w + R
    xq1 = x0 + w + R
    if yq0 < 0 or xq0 < 0 or yq1 > _N or xq1 > _N:
        return None
    Pp = P[y0:y0 + w, x0:x0 + w]
    Pp = (Pp - float(Pp.mean())) * _gauss_win(half, sig)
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
    H, W = C.shape
    if jp <= 0 or jp >= H - 1 or ip <= 0 or ip >= W - 1:
        return None
    cp = float(C[jp, ip])
    if cp <= 0.0:
        return None
    z = float((cp - float(np.mean(C))) / sd)
    if not np.isfinite(z) or z < zthr:
        return None
    dx, dy = _subpix(C, jp, ip)
    u = float(ip - R + dx)
    v = float(jp - R + dy)
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    if abs(u) > 12.0 or abs(v) > 12.0:
        return None
    return u, v, float(min(z, 12.0))


def _field_from_samples(samples, sigma, baseU=None, baseV=None, bw=0.02):
    U = np.zeros((_N, _N), float)
    V = np.zeros((_N, _N), float)
    W = np.zeros((_N, _N), float)
    ss = 2.0 * sigma * sigma
    for rx, ry, u, v, z in samples:
        wc = float(np.clip(z - 1.8, 0.25, 8.0))
        ww = np.exp(-((_X - (_C + rx)) ** 2 +
                      (_Y - (_C + ry)) ** 2) / ss) * wc
        U += ww * u
        V += ww * v
        W += ww
    if baseU is not None:
        U += bw * baseU
        V += bw * baseV
        W += bw
    else:
        U += 1e-6
        V += 1e-6
        W += 1e-6
    W = np.maximum(W, 1e-12)
    return U / W, V / W


def _central_patch(S, rad=5.8):
    if not S:
        return None
    sel = [s for s in S if abs(s[0]) <= rad and abs(s[1]) <= rad]
    if len(sel) < 3:
        sel = [s for s in S if (s[0] * s[0] + s[1] * s[1]) <= 12.0 ** 2]
    if len(sel) < 2:
        return None
    u = float(np.mean([s[2] for s in sel]))
    v = float(np.mean([s[3] for s in sel]))
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    return u, v


def _detect(D, cap=520):
    sm = nd.gaussian_filter(D, 0.75, mode='nearest')
    med = float(np.median(sm))
    mad = 1.4826 * float(np.median(np.abs(sm - med)))
    if not np.isfinite(mad) or mad < 1e-7:
        sd = float(np.std(sm))
        mad = max(0.2 * sd, 1e-7)
    thr = med + 2.7 * mad
    mx = nd.maximum_filter(sm, size=3, mode='nearest')
    cand = (sm >= mx - 1e-12) & (sm > thr)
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
        dx = _axis_sub(sm[y, x - 1], sm[y, x], sm[y, x + 1])
        dy = _axis_sub(sm[y - 1, x], sm[y, x], sm[y + 1, x])
        pos[k, 0] = x + float(np.clip(dx, -0.8, 0.8))
        pos[k, 1] = y + float(np.clip(dy, -0.8, 0.8))
    return pos, np.maximum(amps, 1e-9)


def _particle_estimate(D, samples, U1, V1):
    fa, aa = _detect(D, cap=420)
    if len(fa) == 0:
        return None
    keep = ((np.abs(fa[:, 0] - _C) <= 18.0) &
            (np.abs(fa[:, 1] - _C) <= 18.0))
    fa, aa = fa[keep], aa[keep]
    if len(fa) < 4:
        return None
    fb, ab = _detect(D if False else D, cap=520)
    if len(fb) < 4:
        return None

    n = len(fa)
    if not samples:
        pred = np.column_stack([U1[fa[:, 1].astype(int), fa[:, 0].astype(int)],
                                V1[fa[:, 1].astype(int), fa[:, 0].astype(int)]])
    else:
        pu = np.zeros(n)
        pv = np.zeros(n)
        ws = np.zeros(n)
        ss = 2.0 * 6.0 * 6.0
        for rx, ry, u, v, z in samples:
            wc = float(np.clip(z - 1.8, 0.25, 8.0))
            d2 = ((fa[:, 0] - (_C + rx)) ** 2 +
                  (fa[:, 1] - (_C + ry)) ** 2)
            ww = np.exp(-d2 / ss) * wc
            pu += ww * u
            pv += ww * v
            ws += ww
        ix = np.clip(fa[:, 0].astype(int), 0, _N - 1)
        iy = np.clip(fa[:, 1].astype(int), 0, _N - 1)
        bu = U1[iy, ix]
        bv = V1[iy, ix]
        pu = (pu + 0.02 * bu) / (ws + 0.02 + 1e-12)
        pv = (pv + 0.02 * bv) / (ws + 0.02 + 1e-12)
        pred = np.column_stack([pu, pv])

    px = fa[:, 0] + pred[:, 0]
    py = fa[:, 1] + pred[:, 1]
    dx = fb[None, :, 0] - px[:, None]
    dy = fb[None, :, 1] - py[:, None]
    d2 = dx * dx + dy * dy
    jmin = np.argmin(d2, axis=1)
    imin = np.argmin(d2, axis=0)
    rows = np.arange(n)
    tol = 2.25
    good = ((imin[jmin] == rows) &
            (d2[rows, jmin] < tol * tol))
    idx = np.nonzero(good)[0]
    if len(idx) < 4:
        return None
    jj = jmin[idx]
    arat = ab[jj] / np.maximum(aa[idx], 1e-9)
    ok = (arat > 0.08) & (arat < 12.0)
    idx, jj = idx[ok], jj[ok]
    if len(idx) < 4:
        return None

    pos = fa[idx]
    disp = fb[jj] - pos
    rx = pos[:, 0] - _C
    ry = pos[:, 1] - _C
    inside = (np.abs(rx) <= 14.0) & (np.abs(ry) <= 14.0)
    if int(np.count_nonzero(inside)) < 4:
        return None
    idx2 = np.nonzero(inside)[0]
    rx, ry, disp = rx[idx2], ry[idx2], disp[idx2]
    ampw = np.sqrt(np.maximum(aa[idx[idx2]] * ab[jj[idx2]], 1e-12))
    medamp = float(np.median(ampw)) + 1e-12
    ampw = np.clip(ampw / medamp, 0.25, 3.0)

    # remove gross mismatches without removing a genuine second shear layer
    mu0 = np.median(disp, axis=0)
    dev0 = np.hypot(disp[:, 0] - mu0[0], disp[:, 1] - mu0[1])
    keep2 = dev0 < 5.2
    if int(np.count_nonzero(keep2)) >= 4:
        rx, ry, disp, ampw = rx[keep2], ry[keep2], disp[keep2], ampw[keep2]

    sv = 2.0 * 7.0 * 7.0
    wg = np.exp(-(rx * rx + ry * ry) / sv) * ampw
    sw = float(wg.sum())
    if sw < 1e-9 or len(rx) < 4:
        return None
    mean_d = (disp * wg[:, None]).sum(axis=0) / sw

    X = np.column_stack([np.ones(len(rx)), rx / 10.0, ry / 10.0])
    H = X.T @ (X * wg[:, None])
    tr = float(np.trace(H)) / 3.0
    H += np.eye(3) * max(1e-4 * tr, 1e-10)
    H[1, 1] += 2e-3 * tr
    H[2, 2] += 2e-3 * tr
    try:
        coef = np.linalg.solve(H, X.T @ (wg[:, None] * disp))
        pred2 = X @ coef
        res = np.hypot(pred2[:, 0] - disp[:, 0],
                       pred2[:, 1] - disp[:, 1])
        medres = float(np.median(res))
        if not (np.all(np.isfinite(coef)) and np.isfinite(medres)):
            medres = 9.0
            aff = mean_d
        else:
            aff = np.array([coef[0, 0], coef[0, 1]], float)
    except Exception:
        medres = 9.0
        aff = mean_d

    if medres < 0.36:
        est = aff
        smooth = True
    else:
        est = mean_d
        smooth = False
    if not (np.isfinite(est[0]) and np.isfinite(est[1])):
        return None
    return float(est[0]), float(est[1]), int(len(rx)), float(medres), smooth


def _estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if G is None:
        G = np.zeros_like(A)
    G = np.asarray(G, float)

    eqA = int(np.count_nonzero(A == G))
    eqB = int(np.count_nonzero(B == G))
    masked = (eqA + eqB) > 1200

    if masked:
        vA = (A != G).astype(float)
        vB = (B != G).astype(float)
        D1 = (A - G) * vA
        D2 = (B - G) * vB
    else:
        vA = np.ones_like(A)
        vB = np.ones_like(B)
        D1 = A - G
        D2 = B - G

    P = nd.gaussian_filter(D1, 0.5, mode='nearest')
    Q = nd.gaussian_filter(D2, 0.5, mode='nearest')
    if not (np.all(np.isfinite(P)) and np.all(np.isfinite(Q))):
        P = np.nan_to_num(P)
        Q = np.nan_to_num(Q)

    gu, gv = _sym_global(P, Q, vA, vB)
    if masked:
        return float(np.clip(gu, -14.0, 14.0)), float(np.clip(gv, -14.0, 14.0))

    # coarse PIV field on a 5x5 grid, wide Gaussian windows
    S1 = []
    for oy in _OFF1:
        for ox in _OFF1:
            cy, cx = _F + oy, _F + ox
            r = _patch(P, Q, cy, cx, 14, 11, 8.0, 3.35)
            if r is not None:
                S1.append((float(ox), float(oy), r[0], r[1], r[2]))
    if len(S1) < 4:
        return float(np.clip(gu, -14.0, 14.0)), float(np.clip(gv, -14.0, 14.0))

    arr = np.asarray(S1, float)
    mu = float(np.median(arr[:, 2]))
    mv = float(np.median(arr[:, 3]))
    dev = np.hypot(arr[:, 2] - mu, arr[:, 3] - mv)
    meddev = float(np.median(dev))
    q75 = float(np.percentile(dev, 75))
    mxdev = float(np.max(dev))
    gdev = float(np.hypot(mu - gu, mv - gv))

    if len(S1) < 8:
        hetero = (mxdev > 1.5 or gdev > 1.25)
    else:
        hetero = (meddev > 0.32 or q75 > 0.55 or mxdev > 1.35 or gdev > 0.62)

    if not hetero:
        return float(np.clip(gu, -14.0, 14.0)), float(np.clip(gv, -14.0, 14.0))

    # smooth nonparametric field from coarse vectors; warp B, then refine
    U1, V1 = _field_from_samples(S1, 18.0, baseU=np.full((_N, _N), gu),
                                 baseV=np.full((_N, _N), gv), bw=1e-4)
    xx = np.clip(_X + U1, 0.0, _N - 1.0)
    yy = np.clip(_Y + V1, 0.0, _N - 1.0)
    Qw = nd.map_coordinates(Q, [yy, xx], order=1, mode='nearest')

    S2 = []
    for oy in _OFF2:
        for ox in _OFF2:
            cy, cx = _F + oy, _F + ox
            r = _patch(P, Qw, cy, cx, 11, 6, 7.0, 3.25)
            if r is not None:
                u = float(U1[cy, cx] + r[0])
                v = float(V1[cy, cx] + r[1])
                if np.isfinite(u) and np.isfinite(v):
                    S2.append((float(ox), float(oy), u, v, r[2]))
    if len(S2) < 4:
        cp = None
    else:
        cp2 = _central_patch(S2, 5.8)
        # second deformation using the fine field
        U2, V2 = _field_from_samples(S2, 6.5, baseU=U1, baseV=V1, bw=0.03)
        xx2 = np.clip(_X + U2, 0.0, _N - 1.0)
        yy2 = np.clip(_Y + V2, 0.0, _N - 1.0)
        Qw2 = nd.map_coordinates(Q, [yy2, xx2], order=1, mode='nearest')
        S3 = []
        for oy in _OFF3:
            for ox in _OFF3:
                cy, cx = _F + oy, _F + ox
                r = _patch(P, Qw2, cy, cx, 10, 5, 6.0, 3.15)
                if r is not None:
                    u = float(U2[cy, cx] + r[0])
                    v = float(V2[cy, cx] + r[1])
                    if np.isfinite(u) and np.isfinite(v):
                        S3.append((float(ox), float(oy), u, v, r[2]))
        cp3 = _central_patch(S3, 5.8)
        if cp2 is not None and cp3 is not None:
            cp = (0.45 * cp2[0] + 0.55 * cp3[0],
                  0.45 * cp2[1] + 0.55 * cp3[1])
        elif cp3 is not None:
            cp = cp3
        elif cp2 is not None:
            cp = cp2
        else:
            cp = None

    # independent particle-space estimate for shear layers and sparse cases
    pe = None
    try:
        baseS = S2 if len(S2) >= 4 else S1
        pe = _particle_estimate(D1, baseS, U1, V1)
    except Exception:
        pe = None

    if cp is None and pe is None:
        return float(np.clip(gu, -14.0, 14.0)), float(np.clip(gv, -14.0, 14.0))
    if pe is None:
        u, v = cp
    elif cp is None:
        u, v = pe[0], pe[1]
    else:
        pu, pv, nc, pres, smooth = pe
        if smooth:
            wp = 0.50 if nc >= 8 else 0.34
        else:
            wp = 0.78 if nc >= 9 else 0.56
        u = wp * pu + (1.0 - wp) * cp[0]
        v = wp * pv + (1.0 - wp) * cp[1]

    if not (np.isfinite(u) and np.isfinite(v)):
        return float(np.clip(gu, -14.0, 14.0)), float(np.clip(gv, -14.0, 14.0))
    return float(np.clip(u, -14.0, 14.0)), float(np.clip(v, -14.0, 14.0))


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
        if eq > 1200:
            vA = (A != G).astype(float)
            vB = (B != G).astype(float)
            D1 = (A - G) * vA
            D2 = (B - G) * vB
        else:
            vA = vB = np.ones_like(A)
            D1 = A - G
            D2 = B - G
        P = nd.gaussian_filter(D1, 0.5, mode='nearest')
        Q = nd.gaussian_filter(D2, 0.5, mode='nearest')
        u, v = _sym_global(P, Q, vA, vB)
        if np.isfinite(u) and np.isfinite(v):
            return float(u), float(v)
    except Exception:
        pass
    return 0.0, 0.0
