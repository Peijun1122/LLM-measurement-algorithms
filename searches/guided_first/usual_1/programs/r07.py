import numpy as np
from scipy import ndimage as nd


def _make_window(n, size):
    w = np.zeros((n, n), float)
    h = np.hanning(size)
    k = (n - size) // 2
    w[k:k + size, k:k + size] = np.outer(h, h)
    return w


def _corr_shift(PA, PB, w, FPB, FPB2):
    n = PA.shape[0]
    sw = float(w.sum())
    if sw <= 0:
        return np.zeros((n, n), float)
    wa = w * PA
    sa = float(wa.sum())
    sa2 = float((wa * PA).sum()) - sa * sa / sw
    fwa = np.fft.fft2(wa)
    fw = np.fft.fft2(w)
    sab = np.fft.ifft2(np.conj(fwa) * FPB).real
    sb = np.fft.ifft2(np.conj(fw) * FPB).real
    sb2 = np.fft.ifft2(np.conj(fw) * FPB2).real
    num = sab - (sa * sb) / sw
    va = max(sa2, 1e-12 * max(float((wa * PA).sum()), 1.0))
    vbraw = sb2 - (sb * sb) / sw
    vb = np.maximum(vbraw, 1e-12 * np.maximum(sb2, 1.0))
    return np.fft.fftshift(num / np.sqrt(va * vb))


def _peak(Cs, u0, v0, rad, lim=10):
    n = Cs.shape[0]
    c = n // 2
    xlo = max(-lim, int(np.floor(u0)) - rad)
    xhi = min(lim, int(np.ceil(u0)) + rad)
    ylo = max(-lim, int(np.floor(v0)) - rad)
    yhi = min(lim, int(np.ceil(v0)) + rad)
    if xlo > xhi or ylo > yhi:
        return 0, 0, -1.0, 1
    sub = Cs[c + ylo:c + yhi + 1, c + xlo:c + xhi + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    return xlo + ii, ylo + jj, float(sub[jj, ii]), int(sub.size)


def _base_estimate(PA, PB):
    n = PA.shape[0]
    FPB = np.fft.fft2(PB)
    FPB2 = np.fft.fft2(PB * PB)
    wins = {48: _make_window(n, 48),
            36: _make_window(n, 36),
            26: _make_window(n, 26)}
    surfaces = {s: _corr_shift(PA, PB, wins[s], FPB, FPB2) for s in (48, 36, 26)}

    u48, v48, c48, m48 = _peak(surfaces[48], 0, 0, 10)

    def neff(s):
        w = wins[s]
        return float(w.sum() ** 2 / max((w * w).sum(), 1e-20))

    def score(c, m, s):
        return c - 1.5 * np.sqrt(2.0 * np.log(max(m, 2))) / np.sqrt(max(neff(s), 1.0))

    best_score, bu, bv, bs = score(c48, m48, 48), u48, v48, 48
    u36, v36, c36, m36 = _peak(surfaces[36], u48, v48, 4)
    sc36 = score(c36, m36, 36)
    if sc36 > best_score + 0.004:
        best_score, bu, bv, bs = sc36, u36, v36, 36
    u26, v26, c26, m26 = _peak(surfaces[26], u36, v36, 3)
    sc26 = score(c26, m26, 26)
    if sc26 > best_score + 0.004:
        best_score, bu, bv, bs = sc26, u26, v26, 26

    S = bs
    k = (n - S) // 2
    a = PA[k:k + S, k:k + S]
    w = wins[S][k:k + S, k:k + S]
    yy, xx = np.mgrid[k:k + S, k:k + S].astype(float)
    sw = float(w.sum()) + 1e-12
    ac = a - float((w * a).sum() / sw)
    va = float((w * ac * ac).sum())
    if va <= 0:
        return 0.0, 0.0
    PBsp = nd.spline_filter(PB, order=3, mode='nearest')

    def corr_at(dx, dy):
        b = nd.map_coordinates(PBsp, [yy + dy, xx + dx], order=3,
                               mode='nearest', prefilter=False)
        bc = b - float((w * b).sum() / sw)
        vb = float((w * bc * bc).sum())
        if vb <= 1e-20:
            return -2.0
        return float((w * ac * bc).sum() / np.sqrt(va * vb))

    def qvertex_vals(vals, h):
        offs = (-h, 0.0, h)
        oy, ox = np.meshgrid(offs, offs, indexing='ij')
        x, y, z = ox.ravel(), oy.ravel(), vals.ravel()
        M = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
        coef, *_ = np.linalg.lstsq(M, z, rcond=None)
        _, cx, cy, cxx, cxy, cyy = coef
        H = np.array([[2.0 * cxx, cxy], [cxy, 2.0 * cyy]])
        det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
        if det <= 1e-12 or H[0, 0] >= 0 or H[1, 1] >= 0:
            return 0.0, 0.0, False
        sol = np.linalg.solve(H, np.array([-cx, -cy]))
        return (float(np.clip(sol[0], -1.15 * h, 1.15 * h)),
                float(np.clip(sol[1], -1.15 * h, 1.15 * h)), True)

    u, v = float(bu), float(bv)
    for h in (0.5, 0.25):
        cur = corr_at(u, v)
        vals = np.empty((3, 3), float)
        offs = (-h, 0.0, h)
        for iy, oy in enumerate(offs):
            for ix, ox in enumerate(offs):
                vals[iy, ix] = corr_at(u + ox, v + oy)
        du, dv, ok = qvertex_vals(vals, h)
        if ok:
            un, vn = u + du, v + dv
            if corr_at(un, vn) > cur:
                u, v = un, vn
    return float(np.clip(u, -10.0, 10.0)), float(np.clip(v, -10.0, 10.0))


def _subpix2(C, j, i):
    n0, n1 = C.shape
    dx = dy = 0.0
    if 0 < i < n1 - 1:
        l, c, r = C[j, i - 1], C[j, i], C[j, i + 1]
        d = l - 2.0 * c + r
        if d < -1e-12:
            dx = float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
    if 0 < j < n0 - 1:
        u, c, d = C[j - 1, i], C[j, i], C[j + 1, i]
        q = u - 2.0 * c + d
        if q < -1e-12:
            dy = float(np.clip(0.5 * (u - d) / q, -0.5, 0.5))
    return dx, dy


def _integral_boxes(b, p):
    q = b.shape[0]
    s1 = np.zeros((q + 1, q + 1), float)
    s2 = np.zeros((q + 1, q + 1), float)
    s1[1:, 1:] = np.cumsum(np.cumsum(b, axis=0), axis=1)
    s2[1:, 1:] = np.cumsum(np.cumsum(b * b, axis=0), axis=1)
    r = (q - p) // 2
    i0 = np.arange(2 * r + 1)
    i1 = i0 + p
    def box(S):
        return (S[i1[:, None], i1[None, :]]
                - S[i0[:, None], i1[None, :]]
                - S[i1[:, None], i0[None, :]]
                + S[i0[:, None], i0[None, :]])
    return box(s1), box(s2)


def _qvertex_vals(vals, h):
    offs = (-h, 0.0, h)
    oy, ox = np.meshgrid(offs, offs, indexing='ij')
    x, y, z = ox.ravel(), oy.ravel(), vals.ravel()
    M = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    coef, *_ = np.linalg.lstsq(M, z, rcond=None)
    _, cx, cy, cxx, cxy, cyy = coef
    H = np.array([[2.0 * cxx, cxy], [cxy, 2.0 * cyy]])
    det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
    if det <= 1e-12 or H[0, 0] >= 0 or H[1, 1] >= 0:
        return 0.0, 0.0, False
    sol = np.linalg.solve(H, np.array([-cx, -cy]))
    return (float(np.clip(sol[0], -1.15 * h, 1.15 * h)),
            float(np.clip(sol[1], -1.15 * h, 1.15 * h)), True)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]
    c = (n - 1) / 2.0

    def prep(I):
        D = I - G
        P = nd.gaussian_filter(D, 0.55) - nd.gaussian_filter(D, 3.2)
        med = float(np.median(P))
        sc = 1.4826 * float(np.median(np.abs(P - med))) + 1e-9
        return (P - med) / sc

    PA = prep(A)
    PB = prep(B)

    ubase, vbase = _base_estimate(PA, PB)
    bu = int(round(ubase))
    bv = int(round(vbase))

    # Overlapping local patch correlations around the centre.
    P = 22
    R = 8
    Q = P + 2 * R
    NFFT = 64
    offs = (-16, -8, 0, 8, 16)
    half = (P - 1) / 2.0

    xs, ys, us, vs, ws = [], [], [], [], []
    for dyc in offs:
        for dxc in offs:
            cy = c + dyc
            cx = c + dxc
            ay0 = int(round(cy - half))
            ax0 = int(round(cx - half))
            by0 = ay0 + bv - R
            bx0 = ax0 + bu - R
            if (ay0 < 0 or ax0 < 0 or ay0 + P > n or ax0 + P > n or
                    by0 < 0 or bx0 < 0 or by0 + Q > n or bx0 + Q > n):
                continue

            a = PA[ay0:ay0 + P, ax0:ax0 + P].copy()
            a -= a.mean()
            va = float((a * a).sum())
            if va < 1e-5:
                continue

            b = PB[by0:by0 + Q, bx0:bx0 + Q]
            sum1, sum2 = _integral_boxes(b, P)
            varb = sum2 - sum1 * sum1 / float(P * P)
            varb = np.maximum(varb, 1e-3)

            FA = np.fft.rfft2(a[::-1, ::-1], s=(NFFT, NFFT))
            FB = np.fft.rfft2(b, s=(NFFT, NFFT))
            conv = np.fft.irfft2(FB * FA, s=(NFFT, NFFT))
            s0 = P - 1
            raw = conv[s0:s0 + 2 * R + 1, s0:s0 + 2 * R + 1]
            Czn = raw / np.sqrt(va * varb)

            pj, pi = np.unravel_index(np.argmax(Czn), Czn.shape)
            if pi == 0 or pj == 0 or pi == 2 * R or pj == 2 * R:
                continue
            cp = float(Czn[pj, pi])
            if not np.isfinite(cp) or cp <= 0.04:
                continue
            mC = float(Czn.mean())
            sC = float(Czn.std()) + 1e-9
            z = (cp - mC) / sC
            if z < 0.75:
                continue

            dx, dy = _subpix2(Czn, pj, pi)
            lu = bu + (pi - R) + dx
            lv = bv + (pj - R) + dy
            rr = dxc * dxc + dyc * dyc
            gw = np.exp(-rr / (2.0 * 18.0 * 18.0))
            wt = (cp * cp) * max(z - 0.5, 0.05) * gw
            if wt <= 0.0 or not np.isfinite(wt):
                continue
            xs.append(dxc)
            ys.append(dyc)
            us.append(lu)
            vs.append(lv)
            ws.append(wt)

    if len(ws) < 6:
        return ubase, vbase

    dxa = np.asarray(xs, float)
    dya = np.asarray(ys, float)
    ua = np.asarray(us, float)
    va_ = np.asarray(vs, float)
    w0 = np.asarray(ws, float)

    SCL = 16.0
    xn = dxa / SCL
    yn = dya / SCL
    Xd = np.column_stack([np.ones_like(xn), xn, yn,
                          xn * xn, xn * yn, yn * yn])

    def wfit(w):
        sw = float(w.sum()) + 1e-12
        H = Xd.T @ (Xd * w[:, None])
        H += np.diag([1e-8, 1e-5, 1e-5, 3e-3, 3e-3, 3e-3]) * sw
        H += 1e-10 * np.eye(6)
        try:
            cu = np.linalg.solve(H, Xd.T @ (w * ua))
            cv = np.linalg.solve(H, Xd.T @ (w * va_))
        except np.linalg.LinAlgError:
            return None, None
        return cu, cv

    ww = w0.copy()
    cu = cv = None
    for _ in range(4):
        cu, cv = wfit(ww)
        if cu is None:
            break
        ru = ua - Xd @ cu
        rv = va_ - Xd @ cv
        res = np.hypot(ru, rv)
        sc = 1.4826 * float(np.median(res)) + 1e-6
        sc = float(np.clip(sc, 0.12, 1.2))
        ww = w0 / (1.0 + (res / (2.0 * sc)) ** 2)

    if cu is None or cv is None or not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
        return ubase, vbase
    med_res = float(np.median(np.hypot(ua - Xd @ cu, va_ - Xd @ cv)))
    if med_res > 1.1:
        return ubase, vbase
    if np.hypot(cu[0] - ubase, cv[0] - vbase) > 3.5:
        return ubase, vbase

    # Central window, warped by the fitted flow field.
    S = 26
    k = (n - S) // 2
    yy, xx = np.mgrid[k:k + S, k:k + S].astype(float)
    xxn = (xx - c) / SCL
    yyn = (yy - c) / SCL
    U = (cu[0] + cu[1] * xxn + cu[2] * yyn
         + cu[3] * xxn * xxn + cu[4] * xxn * yyn + cu[5] * yyn * yyn)
    V = (cv[0] + cv[1] * xxn + cv[2] * yyn
         + cv[3] * xxn * xxn + cv[4] * xxn * yyn + cv[5] * yyn * yyn)

    a = PA[k:k + S, k:k + S]
    w = _make_window(n, S)[k:k + S, k:k + S]
    sw = float(w.sum()) + 1e-12
    ac = a - float((w * a).sum() / sw)
    vac = float((w * ac * ac).sum())
    if vac <= 0:
        return ubase, vbase

    PBsp = nd.spline_filter(PB, order=3, mode='nearest')

    def corr_uv(Ufield, Vfield, sx, sy):
        b = nd.map_coordinates(PBsp,
                               [yy + Vfield + sy, xx + Ufield + sx],
                               order=3, mode='nearest', prefilter=False)
        bc = b - float((w * b).sum() / sw)
        vb = float((w * bc * bc).sum())
        if vb <= 1e-20:
            return -2.0
        return float((w * ac * bc).sum() / np.sqrt(vac * vb))

    U0 = np.full_like(xx, ubase)
    V0 = np.full_like(xx, vbase)
    cb = corr_uv(U0, V0, 0.0, 0.0)

    # Find the small residual translation on the deformed image.
    sx = sy = 0.0
    converged = False
    seen = {(0.0, 0.0)}
    for _ in range(3):
        best = -1e9
        bx = by = 0
        for oy in (-1.0, 0.0, 1.0):
            for ox in (-1.0, 0.0, 1.0):
                val = corr_uv(U, V, sx + ox, sy + oy)
                if val > best:
                    best = val
                    bx, by = ox, oy
        if bx == 0.0 and by == 0.0:
            converged = True
            break
        ns = (sx + bx, sy + by)
        if ns in seen:
            sx, sy = ns
            converged = True
            break
        sx, sy = ns
        seen.add((sx, sy))

    if not converged:
        return ubase, vbase

    for h in (0.5, 0.25):
        cur = corr_uv(U, V, sx, sy)
        offs_h = (-h, 0.0, h)
        vals = np.empty((3, 3), float)
        for iy, oy in enumerate(offs_h):
            for ix, ox in enumerate(offs_h):
                vals[iy, ix] = corr_uv(U, V, sx + ox, sy + oy)
        du, dv, ok = _qvertex_vals(vals, h)
        if ok:
            nsx, nsy = sx + du, sy + dv
            if corr_uv(U, V, nsx, nsy) > cur:
                sx, sy = nsx, nsy

    if abs(sx) > 3.2 or abs(sy) > 3.2:
        return ubase, vbase

    cw = corr_uv(U, V, sx, sy)
    uf = float(cu[0] + sx)
    vf = float(cv[0] + sy)

    if (np.isfinite(uf) and np.isfinite(vf) and abs(uf) < 10.0 and abs(vf) < 10.0
            and cw > cb + 0.003
            and np.hypot(uf - ubase, vf - vbase) < 2.6):
        return uf, vf
    return ubase, vbase
