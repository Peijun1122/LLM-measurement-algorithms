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


def _subpix(C, j, i):
    n0, n1 = C.shape
    dx = dy = 0.0
    if 0 < i < n1 - 1:
        l, c, r = C[j, i - 1], C[j, i], C[j, i + 1]
        d = l - 2.0 * c + r
        if d < -1e-12:
            dx = float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
    if 0 < j < n0 - 1:
        a, c, b = C[j - 1, i], C[j, i], C[j + 1, i]
        d = a - 2.0 * c + b
        if d < -1e-12:
            dy = float(np.clip(0.5 * (a - b) / d, -0.5, 0.5))
    return dx, dy


def _peak(C, guess=(0.0, 0.0), rad=10, lim=10):
    n = C.shape[0]
    c = n // 2
    gx, gy = guess
    xlo = max(-lim, int(np.floor(gx)) - rad)
    xhi = min(lim, int(np.ceil(gx)) + rad)
    ylo = max(-lim, int(np.floor(gy)) - rad)
    yhi = min(lim, int(np.ceil(gy)) + rad)
    if xlo > xhi or ylo > yhi:
        return 0.0, 0.0, -1.0, 0.0, 1

    sub = C[c + ylo:c + yhi + 1, c + xlo:c + xhi + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    jabs = c + ylo + jj
    iabs = c + xlo + ii
    cp = float(sub[jj, ii])
    dx, dy = _subpix(C, jabs, iabs)

    sq = C[c - lim:c + lim + 1, c - lim:c + lim + 1]
    med = float(np.median(sq))
    mad = 1.4826 * float(np.median(np.abs(sq - med))) + 1e-6
    z = (cp - med) / mad
    if not np.isfinite(z):
        z = 0.0
    return (float(xlo + ii + dx), float(ylo + jj + dy),
            cp, float(z), int(sub.size))


def _qvertex(vals, h):
    offs = (-h, 0.0, h)
    oy, ox = np.meshgrid(offs, offs, indexing='ij')
    x = ox.ravel()
    y = oy.ravel()
    z = vals.ravel()
    M = np.column_stack([np.ones_like(x), x, y,
                         x * x, x * y, y * y])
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


def _refine(PA, PBsp, n, S, u0, v0):
    k = (n - S) // 2
    a = PA[k:k + S, k:k + S]
    h1 = np.hanning(S)
    w = np.outer(h1, h1)
    yy, xx = np.mgrid[k:k + S, k:k + S].astype(float)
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

    u = float(u0)
    v = float(v0)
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
            un = float(np.clip(u + du, -9.8, 9.8))
            vn = float(np.clip(v + dv, -9.8, 9.8))
            if corr_at(un, vn) > cur + 1e-8:
                u, v = un, vn
    return float(np.clip(u, -9.8, 9.8)), float(np.clip(v, -9.8, 9.8))


def _score_shift(PA, PBsp, n, S, dx, dy):
    k = (n - S) // 2
    a = PA[k:k + S, k:k + S]
    h1 = np.hanning(S)
    w = np.outer(h1, h1)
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


def _fit_flow(nodes, c, D):
    N = len(nodes)
    if N < 7:
        return None
    x = np.array([z[0] for z in nodes], float)
    y = np.array([z[1] for z in nodes], float)
    du = np.array([z[2] for z in nodes], float)
    dv = np.array([z[3] for z in nodes], float)
    bw = np.array([z[4] for z in nodes], float)
    bw = np.maximum(bw, 1e-6)

    tx = (x - c) / D
    ty = (y - c) / D
    X = np.column_stack([np.ones(N), tx, ty,
                         tx * tx, tx * ty, ty * ty])
    Y = np.column_stack([du, dv])
    ww = bw.copy()
    C = np.zeros((6, 2), float)

    for _ in range(5):
        sw = float(ww.sum()) + 1e-12
        H = (X * ww[:, None]).T @ X
        pen = np.array([0.0, 0.0, 0.0, 0.14, 0.08, 0.14]) * sw
        H = H + np.diag(pen + 1e-11)
        try:
            C = np.linalg.solve(H, X.T @ (ww[:, None] * Y))
        except np.linalg.LinAlgError:
            return None
        res = np.hypot(Y[:, 0] - X @ C[:, 0],
                       Y[:, 1] - X @ C[:, 1])
        sc = 1.4826 * float(np.median(res)) + 0.03
        sc = float(np.clip(sc, 0.035, 0.80))
        ww = bw / (1.0 + (res / (2.5 * sc)) ** 2)

    if not np.all(np.isfinite(C)):
        return None
    res = np.hypot(Y[:, 0] - X @ C[:, 0],
                   Y[:, 1] - X @ C[:, 1])
    med = float(np.median(res))
    inl = float(np.mean(res < 0.55))
    return C, med, inl


def _field_poly(C, tx, ty):
    u = (C[0, 0] + C[1, 0] * tx + C[2, 0] * ty +
         C[3, 0] * tx * tx + C[4, 0] * tx * ty +
         C[5, 0] * ty * ty)
    v = (C[0, 1] + C[1, 1] * tx + C[2, 1] * ty +
         C[3, 1] * tx * tx + C[4, 1] * tx * ty +
         C[5, 1] * ty * ty)
    return u, v


def _refine_field(PA, PBsp, n, S, U, V, u0, v0):
    k = (n - S) // 2
    a = PA[k:k + S, k:k + S]
    h1 = np.hanning(S)
    w = np.outer(h1, h1)
    yy, xx = np.mgrid[k:k + S, k:k + S].astype(float)
    Up = U[k:k + S, k:k + S]
    Vp = V[k:k + S, k:k + S]
    sw = float(w.sum()) + 1e-20
    ac = a - float((w * a).sum() / sw)
    va = float((w * ac * ac).sum())
    if va <= 1e-18:
        return float(u0), float(v0), -2.0

    def corr_at(dx, dy):
        b = nd.map_coordinates(PBsp,
                               [yy + Vp + dy, xx + Up + dx],
                               order=3, mode='nearest', prefilter=False)
        bc = b - float((w * b).sum() / sw)
        vb = float((w * bc * bc).sum())
        if vb <= 1e-18:
            return -2.0
        return float((w * ac * bc).sum() / np.sqrt(va * vb))

    u = float(np.clip(u0, -6.0, 6.0))
    v = float(np.clip(v0, -6.0, 6.0))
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
            un = float(np.clip(u + du, -6.0, 6.0))
            vn = float(np.clip(v + dv, -6.0, 6.0))
            if corr_at(un, vn) > cur + 1e-8:
                u, v = un, vn
    return u, v, float(corr_at(u, v))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)

    PA = _prep(A, G)
    PB = _prep(B, G)
    PBsp = nd.spline_filter(PB, order=3, mode='nearest')
    FPB = np.fft.fft2(PB)
    FPB2 = np.fft.fft2(PB * PB)

    # ---- r03-style multi-scale rigid baseline ----
    scales = (48, 36, 26)
    wins = {S: _window_at(n, S, c, c) for S in scales}
    surfs = {S: _corr_surface(PA, wins[S], FPB, FPB2) for S in scales}

    def neff(S):
        w = wins[S]
        return float(w.sum() ** 2 / max((w * w).sum(), 1e-22))

    def sc_value(cp, m, S):
        return cp - 1.5 * np.sqrt(2.0 * np.log(max(m, 2))) / np.sqrt(max(neff(S), 1.0))

    u48, v48, cp48, z48, m48 = _peak(surfs[48], (0.0, 0.0), 10)
    best_score = sc_value(cp48, m48, 48)
    best = (48, u48, v48)

    u36, v36, cp36, z36, m36 = _peak(surfs[36], (u48, v48), 4)
    sc36 = sc_value(cp36, m36, 36)
    if sc36 > best_score + 0.004:
        best_score, best = sc36, (36, u36, v36)

    u26, v26, cp26, z26, m26 = _peak(surfs[26], (u36, v36), 3)
    sc26 = sc_value(cp26, m26, 26)
    if sc26 > best_score + 0.004:
        best_score, best = sc26, (26, u26, v26)

    Sbest, ub, vb = best
    u_base, v_base = _refine(PA, PBsp, n, Sbest, ub, vb)
    if not (np.isfinite(u_base) and np.isfinite(v_base)):
        return 0.0, 0.0

    # ---- Robust local quadratic field from a 3x3 grid of patches ----
    Snode = 22
    D = 11.0
    nodes = []
    for oy in (-D, 0.0, D):
        for ox in (-D, 0.0, D):
            cx = c + ox
            cy = c + oy
            wnode = _window_at(n, Snode, cx, cy)
            Cn = _corr_surface(PA, wnode, FPB, FPB2)
            up, vp, cp, z, _ = _peak(Cn, (u_base, v_base), rad=8, lim=10)
            if (not np.isfinite(up)) or (not np.isfinite(vp)):
                continue
            if cp < 0.025 or z < 2.2:
                continue
            rr = ox * ox + oy * oy
            wgt = max(cp, 0.005) * float(np.clip(z - 1.4, 0.15, 8.0))
            wgt *= 1.0 + 0.55 * np.exp(-rr / (2.0 * D * D))
            nodes.append((cx, cy, up, vp, wgt))

    fit = _fit_flow(nodes, c, D)
    if fit is not None:
        C, med_res, inlier = fit
        if (np.isfinite(med_res) and med_res < 0.48 and
                inlier > 0.55 and len(nodes) >= 7):
            ku = float((C[3, 0] + C[5, 0]) / (D * D))
            kv = float((C[3, 1] + C[5, 1]) / (D * D))
            sp = _window_variance(Snode)

            txg = (X - c) / D
            tyg = (Y - c) / D
            Upoly, Vpoly = _field_poly(C, txg, tyg)
            Uest = np.clip(Upoly - ku * sp, -9.8, 9.8)
            Vest = np.clip(Vpoly - kv * sp, -9.8, 9.8)

            if np.all(np.isfinite(Uest)) and np.all(np.isfinite(Vest)):
                PBw = nd.map_coordinates(PBsp, [Y + Vest, X + Uest],
                                         order=3, mode='nearest',
                                         prefilter=False)
                FPBw = np.fft.fft2(PBw)
                FPBw2 = np.fft.fft2(PBw * PBw)
                Sres = 18
                wres = _window_at(n, Sres, c, c)
                Cres = _corr_surface(PA, wres, FPBw, FPBw2)
                ur0, vr0, cpr, zr, _ = _peak(Cres, (0.0, 0.0),
                                             rad=5, lim=8)

                if np.isfinite(ur0) and np.isfinite(vr0) and zr > 2.2:
                    ur, vr, sc_warp = _refine_field(
                        PA, PBsp, n, Sres, Uest, Vest, ur0, vr0)
                    sc_rigid = _score_shift(PA, PBsp, n, Sres,
                                            u_base, v_base)

                    cand_u = C[0, 0] + ku * (8.25 - sp) + ur
                    cand_v = C[0, 1] + kv * (8.25 - sp) + vr
                    diff = float(np.hypot(cand_u - u_base,
                                          cand_v - v_base))

                    if (np.isfinite(cand_u) and np.isfinite(cand_v)
                            and np.isfinite(sc_warp)
                            and sc_warp > sc_rigid + 0.0035
                            and np.hypot(ur, vr) < 2.8
                            and diff < 7.0):
                        return (float(np.clip(cand_u, -9.8, 9.8)),
                                float(np.clip(cand_v, -9.8, 9.8)))

    if not (np.isfinite(u_base) and np.isfinite(v_base)):
        return 0.0, 0.0
    return (float(np.clip(u_base, -9.8, 9.8)),
            float(np.clip(v_base, -9.8, 9.8)))
