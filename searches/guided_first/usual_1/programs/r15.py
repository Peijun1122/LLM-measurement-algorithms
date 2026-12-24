import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    P = nd.gaussian_filter(D, 0.55) - nd.gaussian_filter(D, 3.20)
    return P - float(np.median(P))


def _window_at(n, S, cx, cy):
    h = np.hanning(S)
    w = np.zeros((n, n), float)
    sx = int(round(cx - (S - 1) / 2.0))
    sy = int(round(cy - (S - 1) / 2.0))
    sx = min(max(sx, 0), n - S)
    sy = min(max(sy, 0), n - S)
    w[sy:sy + S, sx:sx + S] = np.outer(h, h)
    return w


def _window_variance(S):
    h = np.hanning(S)
    xs = np.arange(S, dtype=float) - (S - 1) / 2.0
    return float((h * xs * xs).sum() / max(h.sum(), 1e-20))


def _corr_surface(PA, w, FPB, FPB2):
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
    return np.fft.fftshift(num / np.sqrt(va * vb))


def _peak(C, guess=(0.0, 0.0), rad=10, lim=10):
    n = C.shape[0]
    c = n // 2
    gx, gy = guess
    xlo = max(-lim, int(np.floor(gx)) - rad)
    xhi = min(lim, int(np.ceil(gx)) + rad)
    ylo = max(-lim, int(np.floor(gy)) - rad)
    yhi = min(lim, int(np.ceil(gy)) + rad)
    if xlo > xhi or ylo > yhi:
        return 0.0, 0.0, -1.0, 0.0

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
    return (float(np.clip(sol[0], -1.15 * h, 1.15 * h)),
            float(np.clip(sol[1], -1.15 * h, 1.15 * h)), True)


def _refine_patch(PA, PBsp, S, cx, cy, u0, v0):
    n = PA.shape[0]
    sx = int(round(cx - (S - 1) / 2.0))
    sy = int(round(cy - (S - 1) / 2.0))
    sx = min(max(sx, 0), n - S)
    sy = min(max(sy, 0), n - S)
    h1 = np.hanning(S)
    w = np.outer(h1, h1)
    yy, xx = np.mgrid[sy:sy + S, sx:sx + S].astype(float)
    a = PA[sy:sy + S, sx:sx + S]
    sw = float(w.sum()) + 1e-20
    ac = a - float((w * a).sum() / sw)
    va = float((w * ac * ac).sum())
    if va <= 1e-18:
        return float(u0), float(v0)

    def corr_at(dx, dy):
        b = nd.map_coordinates(PBsp, [yy + dy, xx + dx],
                               order=3, mode='nearest', prefilter=False)
        bc = b - float((w * b).sum() / sw)
        vb = float((w * bc * bc).sum())
        if vb <= 1e-18:
            return -2.0
        return float((w * ac * bc).sum() / np.sqrt(va * vb))

    u = float(np.clip(u0, -10.0, 10.0))
    v = float(np.clip(v0, -10.0, 10.0))
    for h in (0.50, 0.25):
        cur = corr_at(u, v)
        offs = (-h, 0.0, h)
        vals = np.empty((3, 3), float)
        for iy, oy in enumerate(offs):
            for ix, ox in enumerate(offs):
                if ix == 1 and iy == 1:
                    vals[iy, ix] = cur
                else:
                    vals[iy, ix] = corr_at(u + ox, v + oy)
        du, dv, ok = _qvertex(vals, h)
        if ok:
            un = float(np.clip(u + du, -10.0, 10.0))
            vn = float(np.clip(v + dv, -10.0, 10.0))
            if corr_at(un, vn) > cur + 1e-9:
                u, v = un, vn
    return float(np.clip(u, -10.0, 10.0)), float(np.clip(v, -10.0, 10.0))


def _score_shift(PA, PBsp, n, S, dx, dy):
    k = (n - S) // 2
    h1 = np.hanning(S)
    w = np.outer(h1, h1)
    a = PA[k:k + S, k:k + S]
    yy, xx = np.mgrid[k:k + S, k:k + S].astype(float)
    sw = float(w.sum()) + 1e-20
    ac = a - float((w * a).sum() / sw)
    va = float((w * ac * ac).sum())
    if va <= 1e-18:
        return -2.0
    b = nd.map_coordinates(PBsp, [yy + dy, xx + dx],
                           order=3, mode='nearest', prefilter=False)
    bc = b - float((w * b).sum() / sw)
    vb = float((w * bc * bc).sum())
    if vb <= 1e-18:
        return -2.0
    return float((w * ac * bc).sum() / np.sqrt(va * vb))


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

    # ---- Stable r03-style multi-scale rigid estimate ----
    scales = (48, 36, 26)
    wins = {S: _window_at(n, S, c, c) for S in scales}
    surfs = {S: _corr_surface(PA, wins[S], FPB, FPB2) for S in scales}

    def neff(S):
        w = wins[S]
        return float(w.sum() ** 2 / max((w * w).sum(), 1e-22))

    def sc_value(cp, m, S):
        return cp - 1.5 * np.sqrt(2.0 * np.log(max(m, 2))) / np.sqrt(max(neff(S), 1.0))

    u48, v48, cp48, z48 = _peak(surfs[48], (0.0, 0.0), 10)
    m48 = 21 * 21
    best_score = sc_value(cp48, m48, 48)
    best_S, bu, bv = 48, u48, v48

    u36, v36, cp36, z36 = _peak(surfs[36], (u48, v48), 4)
    m36 = 9 * 9
    sc36 = sc_value(cp36, m36, 36)
    if sc36 > best_score + 0.004:
        best_score, best_S, bu, bv = sc36, 36, u36, v36

    u26, v26, cp26, z26 = _peak(surfs[26], (u36, v36), 3)
    m26 = 7 * 7
    sc26 = sc_value(cp26, m26, 26)
    if sc26 > best_score + 0.004:
        best_score, best_S, bu, bv = sc26, 26, u26, v26

    u_base, v_base = _refine_patch(PA, PBsp, best_S, c, c, bu, bv)
    if not (np.isfinite(u_base) and np.isfinite(v_base)):
        return 0.0, 0.0

    # ---- Estimate the velocity Hessian from five overlapping patches ----
    # For a quadratic field, a symmetric Hann window of variance s2 returns
    # u(center) + 0.5*(u_xx+u_yy)*s2.  Five patches give the second
    # derivatives, which let us remove that aperture bias.
    Sp = 24
    D = 12.0
    nodes = ((0.0, 0.0), (D, 0.0), (-D, 0.0),
             (0.0, D), (0.0, -D))
    vals_u = []
    vals_v = []
    cps = []
    zs = []
    ok_nodes = True

    for ox, oy in nodes:
        wnode = _window_at(n, Sp, c + ox, c + oy)
        C = _corr_surface(PA, wnode, FPB, FPB2)
        up, vp, cp, z = _peak(C, (u_base, v_base), rad=7, lim=10)
        if (not np.isfinite(cp)) or cp < 0.030 or z < 2.8:
            ok_nodes = False
            break
        up, vp = _refine_patch(PA, PBsp, Sp, c + ox, c + oy, up, vp)
        if not (np.isfinite(up) and np.isfinite(vp)):
            ok_nodes = False
            break
        vals_u.append(up)
        vals_v.append(vp)
        cps.append(cp)
        zs.append(z)

    ans_u, ans_v = float(u_base), float(v_base)

    if ok_nodes:
        u0, uxp, uxm, uyp, uym = vals_u
        v0, vxp, vxm, vyp, vym = vals_v

        uxx = (uxp + uxm - 2.0 * u0) / (D * D)
        uyy = (uyp + uym - 2.0 * u0) / (D * D)
        vxx = (vxp + vxm - 2.0 * v0) / (D * D)
        vyy = (vyp + vym - 2.0 * v0) / (D * D)

        trace_u = uxx + uyy
        trace_v = vxx + vyy

        s2 = _window_variance(best_S)
        factor = 0.5 * (8.25 - s2)
        corr_u = float(np.clip(factor * trace_u, -0.95, 0.95))
        corr_v = float(np.clip(factor * trace_v, -0.95, 0.95))

        zmin = float(min(zs))
        cpmin = float(min(cps))
        conf = min(1.0, max(0.0, zmin / 5.5)) * min(1.0, max(0.0, cpmin / 0.060))
        conf = float(np.clip(conf, 0.0, 1.0))
        corr_u *= 0.75 * conf
        corr_v *= 0.75 * conf

        if np.hypot(corr_u, corr_v) > 0.012:
            cu = float(np.clip(u_base + corr_u, -9.8, 9.8))
            cv = float(np.clip(v_base + corr_v, -9.8, 9.8))

            # Independent check near the requested central support.
            sbase16 = _score_shift(PA, PBsp, n, 16, u_base, v_base)
            sbase20 = _score_shift(PA, PBsp, n, 20, u_base, v_base)
            scand16 = _score_shift(PA, PBsp, n, 16, cu, cv)
            scand20 = _score_shift(PA, PBsp, n, 20, cu, cv)
            sb = 0.62 * sbase16 + 0.38 * sbase20
            sc = 0.62 * scand16 + 0.38 * scand20
            sc0 = 0.62 * sbase16 + 0.38 * sbase20

            if sc >= sb - 0.0015:
                ans_u, ans_v = cu, cv
            elif sc >= sb - 0.0040:
                ans_u = u_base + 0.5 * corr_u
                ans_v = v_base + 0.5 * corr_v
            else:
                ans_u, ans_v = u_base, v_base

    if not (np.isfinite(ans_u) and np.isfinite(ans_v)):
        return 0.0, 0.0
    return (float(np.clip(ans_u, -9.8, 9.8)),
            float(np.clip(ans_v, -9.8, 9.8)))
