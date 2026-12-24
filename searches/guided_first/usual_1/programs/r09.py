import numpy as np
from scipy import ndimage as nd


def _hann(n):
    h = np.hanning(n + 2)[1:-1]
    return np.outer(h, h)


def _prep(I, G):
    D = I - G
    P = nd.gaussian_filter(D, 0.70) - nd.gaussian_filter(D, 3.20)
    med = float(np.median(P))
    mad = 1.4826 * float(np.median(np.abs(P - med))) + 1e-9
    return (P - med) / mad


def _batch_corr(PA, PB, c, offs, P, R, NFFT):
    """Weighted ZNCC of Hann-windowed A patches against sliding B patches."""
    Q = P + 2 * R
    L = 2 * R + 1
    M = len(offs)
    W = _hann(P)
    sw = float(W.sum())
    A = np.empty((M, P, P), float)
    B = np.empty((M, Q, Q), float)
    for m, (ox, oy) in enumerate(offs):
        ax = int(round(c + ox - (P - 1) / 2.0))
        ay = int(round(c + oy - (P - 1) / 2.0))
        A[m] = PA[ay:ay + P, ax:ax + P]
        B[m] = PB[ay - R:ay - R + Q, ax - R:ax - R + Q]

    mA = (A * W).sum(axis=(1, 2)) / sw
    Ac = A - mA[:, None, None]
    AW = Ac * W
    va = (AW * Ac).sum(axis=(1, 2)) + 1e-12

    FA = np.fft.rfft2(AW[:, ::-1, ::-1], s=(NFFT, NFFT), axes=(-2, -1))
    FB = np.fft.rfft2(B, s=(NFFT, NFFT), axes=(-2, -1))
    FB2 = np.fft.rfft2(B * B, s=(NFFT, NFFT), axes=(-2, -1))
    FW = np.fft.rfft2(W[::-1, ::-1], s=(NFFT, NFFT))

    s0 = P - 1
    s1 = s0 + L
    num = np.fft.irfft2(FB * FA, s=(NFFT, NFFT), axes=(-2, -1))[:, s0:s1, s0:s1]
    sb = np.fft.irfft2(FB * FW, s=(NFFT, NFFT), axes=(-2, -1))[:, s0:s1, s0:s1]
    sb2 = np.fft.irfft2(FB2 * FW, s=(NFFT, NFFT), axes=(-2, -1))[:, s0:s1, s0:s1]

    mB = sb / sw
    vb = np.maximum(sb2 - sw * mB * mB, 1e-9)
    C = num / np.sqrt(va[:, None, None] * vb)
    C = np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)

    us = np.zeros(M)
    vs = np.zeros(M)
    ws = np.zeros(M)
    for m in range(M):
        Cm = C[m]
        jj, ii = np.unravel_index(np.argmax(Cm), Cm.shape)
        cp = float(Cm[jj, ii])
        if cp <= 0.03:
            continue
        mask = np.ones_like(Cm, bool)
        mask[max(jj - 1, 0):jj + 2, max(ii - 1, 0):ii + 2] = False
        vals = Cm[mask]
        if vals.size >= 8:
            med = float(np.median(vals))
            mad = 1.4826 * float(np.median(np.abs(vals - med))) + 1e-6
        else:
            med = float(np.median(Cm))
            mad = 1.4826 * float(np.median(np.abs(Cm - med))) + 1e-6
        z = (cp - med) / mad
        if z < 1.0:
            continue
        dx = 0.0
        dy = 0.0
        if 0 < ii < L - 1:
            l, cc, r = Cm[jj, ii - 1], Cm[jj, ii], Cm[jj, ii + 1]
            d = l - 2.0 * cc + r
            if d < -1e-12:
                dx = float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
        if 0 < jj < L - 1:
            uu, cc, dd = Cm[jj - 1, ii], Cm[jj, ii], Cm[jj + 1, ii]
            q = uu - 2.0 * cc + dd
            if q < -1e-12:
                dy = float(np.clip(0.5 * (uu - dd) / q, -0.5, 0.5))
        us[m] = (ii - R) + dx
        vs[m] = (jj - R) + dy
        ws[m] = max(cp, 0.0) ** 2 * min(z, 15.0)
    return us, vs, ws


def _fit_local(sx, sy, u, v, w, tx, ty, sigma):
    sx = np.asarray(sx, float)
    sy = np.asarray(sy, float)
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    w = np.asarray(w, float)
    good = np.isfinite(u) & np.isfinite(v) & np.isfinite(w) & (w > 0)
    sx, sy, u, v, w = sx[good], sy[good], u[good], v[good], w[good]
    tx = np.asarray(tx, float)
    ty = np.asarray(ty, float)
    outu = np.zeros(len(tx))
    outv = np.zeros(len(tx))
    if len(sx) == 0:
        return outu, outv
    SCALE = 10.0
    inv2s2 = 1.0 / (2.0 * sigma * sigma)
    for k in range(len(tx)):
        ddx = sx - tx[k]
        ddy = sy - ty[k]
        r2 = ddx * ddx + ddy * ddy
        kern = w * np.exp(-r2 * inv2s2)
        s = float(kern.sum())
        if s <= 1e-12:
            i = int(np.argmin(r2))
            outu[k] = u[i]
            outv[k] = v[i]
            continue
        Xd = np.column_stack([np.ones(len(sx)), ddx / SCALE, ddy / SCALE])
        ww = kern.copy()
        cu = np.array([float((kern * u).sum() / s), 0.0, 0.0])
        cv = np.array([float((kern * v).sum() / s), 0.0, 0.0])
        for _ in range(3):
            H = (Xd * ww[:, None]).T @ Xd
            H = H + np.diag([1e-10, 1e-4, 1e-4]) * (float(ww.sum()) + 1e-12)
            try:
                cu = np.linalg.solve(H, Xd.T @ (ww * u))
                cv = np.linalg.solve(H, Xd.T @ (ww * v))
            except np.linalg.LinAlgError:
                break
            ru = u - Xd @ cu
            rv = v - Xd @ cv
            res = np.hypot(ru, rv)
            sc = 1.4826 * float(np.median(res)) + 0.04
            sc = float(min(max(sc, 0.04), 2.0))
            ww = kern / (1.0 + (res / (2.0 * sc)) ** 2)
        if np.isfinite(cu[0]) and np.isfinite(cv[0]):
            outu[k] = cu[0]
            outv[k] = cv[0]
        else:
            outu[k] = float((kern * u).sum() / s)
            outv[k] = float((kern * v).sum() / s)
    return outu, outv


def _quad_eval(sx, sy, u, v, w, sigma=12.0):
    """Weighted quadratic fit around the centre; returns the mean over the
    central 10x10 pixels (x,y in -4.5..4.5 -> <x^2>=<y^2>=8.25)."""
    sx = np.asarray(sx, float)
    sy = np.asarray(sy, float)
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    w = np.asarray(w, float)
    r2 = sx * sx + sy * sy
    kern = w * np.exp(-r2 / (2.0 * sigma * sigma))
    s = float(kern.sum())
    if s <= 1e-12 or not np.isfinite(s):
        return None
    Xd = np.column_stack([np.ones(len(sx)), sx / 10.0, sy / 10.0,
                          (sx * sx) / 100.0, (sx * sy) / 100.0,
                          (sy * sy) / 100.0])
    H = (Xd * kern[:, None]).T @ Xd
    H = H + np.diag([1e-10, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4]) * s
    try:
        cu = np.linalg.solve(H, Xd.T @ (kern * u))
        cv = np.linalg.solve(H, Xd.T @ (kern * v))
    except np.linalg.LinAlgError:
        return None
    if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
        return None
    uu = float(cu[0] + 8.25 * (cu[3] + cu[5]) / 100.0)
    vv = float(cv[0] + 8.25 * (cv[3] + cv[5]) / 100.0)
    return uu, vv


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]
    c = (n - 1) / 2.0

    PA = _prep(A, G)
    PB = _prep(B, G)

    o5 = [-24.0, -12.0, 0.0, 12.0, 24.0]
    offs1 = [(float(x), float(y)) for y in o5 for x in o5]
    o7 = [-21.0, -14.0, -7.0, 0.0, 7.0, 14.0, 21.0]
    offs7 = [(float(x), float(y)) for y in o7 for x in o7]
    tx1 = np.array([p[0] for p in offs1])
    ty1 = np.array([p[1] for p in offs1])
    tx7 = np.array([p[0] for p in offs7])
    ty7 = np.array([p[1] for p in offs7])

    # ---- Pass 1: coarse absolute correlation on a 5x5 grid ----
    us1, vs1, ws1 = _batch_corr(PA, PB, c, offs1, 32, 10, 96)

    if np.count_nonzero(ws1 > 0) < 3:
        us, vs, ws = _batch_corr(PA, PB, c, [(0.0, 0.0)], 44, 10, 128)
        if ws[0] > 0:
            return (float(np.clip(us[0], -10.0, 10.0)),
                    float(np.clip(vs[0], -10.0, 10.0)))
        return 0.0, 0.0

    fu, fv = _fit_local(tx1, ty1, us1, vs1, ws1, tx7, ty7, 14.0)
    wcur = np.ones(len(tx7))

    PBsp = nd.spline_filter(PB, order=3, mode='nearest')
    Y, X = np.mgrid[:n, :n].astype(float)
    gx7 = (X - c + 21.0) / 7.0
    gy7 = (Y - c + 21.0) / 7.0

    def warp(fu_, fv_):
        Ug = nd.map_coordinates(fu_.reshape(7, 7), [gy7, gx7],
                                order=1, mode='nearest')
        Vg = nd.map_coordinates(fv_.reshape(7, 7), [gy7, gx7],
                                order=1, mode='nearest')
        return nd.map_coordinates(PBsp, [Y + Vg, X + Ug], order=3,
                                  mode='nearest', prefilter=False)

    # ---- Pass 2: residual on 7x7 nodes, 24 px Hann window ----
    Bw = warp(fu, fv)
    us2, vs2, ws2 = _batch_corr(PA, Bw, c, offs7, 24, 6, 64)
    nv2 = int(np.count_nonzero(ws2 > 0))
    if nv2 >= 3:
        med2 = float(np.median(ws2[ws2 > 0]))
        u2 = np.where(ws2 > 0, fu + us2, fu)
        v2 = np.where(ws2 > 0, fv + vs2, fv)
        w2 = np.where(ws2 > 0, ws2, 0.04 * med2)
        fu, fv = _fit_local(tx7, ty7, u2, v2, w2, tx7, ty7, 10.0)
        wcur = w2

    # ---- Pass 3: fine residual, 18 px Hann window ----
    Bw = warp(fu, fv)
    us3, vs3, ws3 = _batch_corr(PA, Bw, c, offs7, 18, 3, 48)
    nv3 = int(np.count_nonzero(ws3 > 0))
    if nv3 >= 6 and nv3 >= 0.6 * len(offs7):
        med3 = float(np.median(ws3[ws3 > 0]))
        u3 = np.where(ws3 > 0, fu + us3, fu)
        v3 = np.where(ws3 > 0, fv + vs3, fv)
        w3 = np.where(ws3 > 0, ws3, 0.06 * med3)
        fu, fv = _fit_local(tx7, ty7, u3, v3, w3, tx7, ty7, 8.5)
        wcur = w3

    res = _quad_eval(tx7, ty7, fu, fv, np.maximum(wcur, 1e-3), 12.0)
    if res is None:
        i0 = int(np.argmin(tx7 * tx7 + ty7 * ty7))
        res = (float(fu[i0]), float(fv[i0]))
    u, v = res
    if not np.isfinite(u) or not np.isfinite(v):
        return 0.0, 0.0
    return float(np.clip(u, -10.0, 10.0)), float(np.clip(v, -10.0, 10.0))
