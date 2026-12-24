import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    D = I - G
    P = nd.gaussian_filter(D, 0.55) - nd.gaussian_filter(D, 3.20)
    return P - float(np.median(P))


def _corr_surface(PA, PB, w, FPB, FPB2):
    n = PA.shape[0]
    sw = float(w.sum()) + 1e-20
    wa = w * PA
    sa = float(wa.sum())
    sa2 = float((wa * PA).sum()) - sa * sa / sw

    fwa = np.fft.fft2(wa)
    fw = np.fft.fft2(w)

    sab = np.fft.ifft2(np.conj(fwa) * FPB).real
    sb = np.fft.ifft2(np.conj(fw) * FPB).real
    sb2 = np.fft.ifft2(np.conj(fw) * FPB2).real

    num = sab - sa * sb / sw
    va = max(sa2, 1e-12 * max(float((wa * PA).sum()), 1.0))
    vb = np.maximum(sb2 - sb * sb / sw,
                    1e-12 * np.maximum(sb2, 1.0))
    C = num / np.sqrt(va * vb)
    return np.fft.fftshift(C)


def _peak(C, guess, rad, lim=10):
    n = C.shape[0]
    c = n // 2
    gx, gy = guess
    xlo = max(-lim, int(np.floor(gx)) - rad)
    xhi = min(lim, int(np.ceil(gx)) + rad)
    ylo = max(-lim, int(np.floor(gy)) - rad)
    yhi = min(lim, int(np.ceil(gy)) + rad)
    if xlo > xhi or ylo > yhi:
        return 0, 0, -1.0, 0.0

    sub = C[c + ylo:c + yhi + 1, c + xlo:c + xhi + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    u = float(xlo + ii)
    v = float(ylo + jj)
    cp = float(sub[jj, ii])

    sq = C[c - lim:c + lim + 1, c - lim:c + lim + 1]
    med = float(np.median(sq))
    mad = 1.4826 * float(np.median(np.abs(sq - med))) + 1e-6
    z = (cp - med) / mad
    if not np.isfinite(z):
        z = 0.0
    return u, v, cp, float(z)


def _qvertex(vals, h):
    offs = (-h, 0.0, h)
    oy, ox = np.meshgrid(offs, offs, indexing='ij')
    x = ox.ravel()
    y = oy.ravel()
    z = vals.ravel()
    M = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    try:
        coef, *_ = np.linalg.lstsq(M, z, rcond=None)
    except np.linalg.LinAlgError:
        return 0.0, 0.0, False
    _, cx, cy, cxx, cxy, cyy = coef
    H = np.array([[2.0 * cxx, cxy], [cxy, 2.0 * cyy]], float)
    det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
    if det <= 1e-12 or H[0, 0] >= 0.0 or H[1, 1] >= 0.0:
        return 0.0, 0.0, False
    try:
        sol = np.linalg.solve(H, np.array([-cx, -cy]))
    except np.linalg.LinAlgError:
        return 0.0, 0.0, False
    du = float(np.clip(sol[0], -1.15 * h, 1.15 * h))
    dv = float(np.clip(sol[1], -1.15 * h, 1.15 * h))
    return du, dv, True


def _direct_refine(PA, PBsp, c, sig, u0, v0):
    n = PA.shape[0]
    rad = int(np.ceil(3.5 * sig))
    x0 = max(0, int(np.floor(c - rad)))
    x1 = min(n, int(np.ceil(c + rad)) + 1)
    y0, y1 = x0, x1

    X = np.arange(x0, x1, dtype=float)
    Y = np.arange(y0, y1, dtype=float)
    XX, YY = np.meshgrid(X, Y)
    w = np.exp(-((XX - c) ** 2 + (YY - c) ** 2) / (2.0 * sig * sig))
    sw = float(w.sum()) + 1e-20
    a = PA[y0:y1, x0:x1]
    ac = a - float((w * a).sum() / sw)
    va = float((w * ac * ac).sum())
    if va <= 1e-18:
        return float(u0), float(v0)

    def corr_at(dx, dy):
        b = nd.map_coordinates(PBsp, [YY + dy, XX + dx],
                               order=3, mode='nearest', prefilter=False)
        bc = b - float((w * b).sum() / sw)
        vb = float((w * bc * bc).sum())
        if vb <= 1e-18:
            return -2.0
        return float((w * ac * bc).sum() / np.sqrt(va * vb))

    u = float(u0)
    v = float(v0)
    for h in (0.5, 0.25):
        cur = corr_at(u, v)
        offs = (-h, 0.0, h)
        vals = np.empty((3, 3), float)
        for iy, oy in enumerate(offs):
            for ix, ox in enumerate(offs):
                vals[iy, ix] = corr_at(u + ox, v + oy)
        du, dv, ok = _qvertex(vals, h)
        if ok:
            un = float(np.clip(u + du, -10.0, 10.0))
            vn = float(np.clip(v + dv, -10.0, 10.0))
            if corr_at(un, vn) > cur:
                u, v = un, vn
    return float(np.clip(u, -10.0, 10.0)), float(np.clip(v, -10.0, 10.0))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]
    c = (n - 1) / 2.0

    PA = _prep(A, G)
    PB = _prep(B, G)
    PBsp = nd.spline_filter(PB, order=3, mode='nearest')

    FPB = np.fft.fft2(PB)
    FPB2 = np.fft.fft2(PB * PB)

    Y, X = np.mgrid[:n, :n].astype(float)
    r2 = (X - c) ** 2 + (Y - c) ** 2

    sigmas = (13.0, 9.5, 6.8)
    rads = (10, 5, 4)
    recs = []
    guess = (0.0, 0.0)

    for sig, rad in zip(sigmas, rads):
        w = np.exp(-r2 / (2.0 * sig * sig))
        C = _corr_surface(PA, PB, w, FPB, FPB2)
        u0, v0, cp, z = _peak(C, guess, rad=rad, lim=10)
        u1, v1 = _direct_refine(PA, PBsp, c, sig, u0, v0)
        recs.append({'v': sig * sig, 'u': u1, 'vvec': v1,
                     'cp': cp, 'z': z})
        if z > 2.5 and np.isfinite(u1) and np.isfinite(v1):
            guess = (u0, v0)

    def good(r, zt=2.5, ct=0.015):
        return (np.isfinite(r['u']) and np.isfinite(r['vvec'])
                and r['z'] > zt and r['cp'] > ct)

    L, M, S = recs[0], recs[1], recs[2]

    if not good(S, 4.5, 0.03) or not good(M) or not good(L):
        if good(M):
            ans_u, ans_v = M['u'], M['vvec']
        elif good(L):
            ans_u, ans_v = L['u'], L['vvec']
        else:
            ans_u, ans_v = L['u'], L['vvec']
        if not (np.isfinite(ans_u) and np.isfinite(ans_v)):
            return 0.0, 0.0
        return (float(np.clip(ans_u, -9.8, 9.8)),
                float(np.clip(ans_v, -9.8, 9.8)))

    vv = np.array([r['v'] for r in recs], float)
    uu = np.array([r['u'] for r in recs], float)
    vv2 = np.array([r['vvec'] for r in recs], float)
    ww = np.array([min(max(r['z'] - 2.0, 0.0), 20.0) ** 2
                   for r in recs], float)

    Sw = float(ww.sum()) + 1e-20
    vmean = float((ww * vv).sum() / Sw)
    umean = float((ww * uu).sum() / Sw)
    vmean2 = float((ww * vv2).sum() / Sw)

    denom = float((ww * (vv - vmean) ** 2).sum()) + 1e-20
    bu = float((ww * (vv - vmean) * (uu - umean)).sum() / denom)
    bv = float((ww * (vv - vmean) * (vv2 - vmean2)).sum() / denom)

    resid2 = 0.0
    for i in range(3):
        ru = uu[i] - (umean + bu * (vv[i] - vmean))
        rv = vv2[i] - (vmean2 + bv * (vv[i] - vmean))
        resid2 += ww[i] * (ru * ru + rv * rv)
    resid = float(np.sqrt(resid2 / Sw))

    v_target = 8.25
    cu = bu * (v_target - vmean)
    cv = bv * (v_target - vmean)
    cmag = float(np.hypot(cu, cv))
    if cmag > 1.5:
        scale = 1.5 / cmag
        cu *= scale
        cv *= scale

    if resid > 0.40:
        if S['z'] >= 5.0 and S['cp'] > 0.05:
            ans_u, ans_v = S['u'], S['vvec']
        else:
            ans_u, ans_v = M['u'], M['vvec']
    else:
        ans_u = umean + 0.85 * cu
        ans_v = vmean2 + 0.85 * cv
        if np.hypot(ans_u - S['u'], ans_v - S['vvec']) > 2.2:
            if S['z'] >= 5.0:
                ans_u, ans_v = S['u'], S['vvec']
            else:
                ans_u, ans_v = M['u'], M['vvec']

    if not (np.isfinite(ans_u) and np.isfinite(ans_v)):
        return 0.0, 0.0
    return (float(np.clip(ans_u, -9.8, 9.8)),
            float(np.clip(ans_v, -9.8, 9.8)))
