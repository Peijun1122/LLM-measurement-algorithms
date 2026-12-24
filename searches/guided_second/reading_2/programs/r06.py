import numpy as np
from scipy import ndimage as nd


_SCALE = 20.0
_C0 = 63.5


def _prep(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    ra = A - G
    rb = B - G

    sa = nd.gaussian_filter(ra, 0.75, mode='nearest') - nd.gaussian_filter(ra, 2.8, mode='nearest')
    sb = nd.gaussian_filter(rb, 0.75, mode='nearest') - nd.gaussian_filter(rb, 2.8, mode='nearest')

    both = np.concatenate((sa.ravel(), sb.ravel()))
    med = float(np.median(both))
    sa -= med
    sb -= med
    mad = 1.4826 * float(np.median(np.abs(both - med)))
    if mad < 1e-7:
        mad = float(np.std(both)) + 1e-7
    sa = np.clip(sa / mad, -20.0, 60.0)
    sb = np.clip(sb / mad, -20.0, 60.0)
    return sa, sb


def _detect(s):
    mx = nd.maximum_filter(s, size=3, mode='nearest')
    mask = (s >= mx - 1e-12) & (s > 2.05)
    mask[:3, :] = False
    mask[-3:, :] = False
    mask[:, :3] = False
    mask[:, -3:] = False
    yi, xi = np.nonzero(mask)
    if yi.size == 0:
        return np.zeros((0, 2), float), np.zeros((0,), float)

    peak = s[yi, xi]
    oy = np.array([d for d in range(-2, 3) for _ in range(-2, 3)], float)
    ox = np.array([d for _ in range(-2, 3) for d in range(-2, 3)], float)

    Y = yi[:, None] + oy[None, :].astype(int)
    X = xi[:, None] + ox[None, :].astype(int)
    patches = s[Y, X]

    base = 0.12 * peak[:, None]
    w = np.maximum(patches - base, 0.0)
    sw = w.sum(axis=1) + 1e-9
    dy = (w * oy[None, :]).sum(axis=1) / sw
    dx = (w * ox[None, :]).sum(axis=1) / sw

    pos = np.empty((yi.size, 2), float)
    pos[:, 0] = yi + dy
    pos[:, 1] = xi + dx
    score = np.clip(peak, 0.3, 8.0)
    return pos, score


def _design(x, y, deg):
    X = x / _SCALE
    Y = y / _SCALE
    if deg == 2:
        return np.stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y], axis=1)
    if deg == 1:
        return np.stack([np.ones_like(X), X, Y], axis=1)
    return np.ones((len(X), 1), float)


def _solve_poly(D, z, base, reg):
    p = D.shape[1]
    w = np.maximum(base, 0.0)
    mx = float(w.max()) if w.size else 0.0
    if mx <= 0.0:
        w = np.ones_like(w)
    else:
        w = w / mx
    coef = np.zeros(p, float)

    for _ in range(4):
        H = D.T @ (D * w[:, None])
        tr = max(float(np.trace(H)), 1e-9)
        pen = np.zeros(p, float)
        pen[0] = 1e-8
        if p >= 3:
            pen[1:3] = 1e-6
        if p == 6:
            pen[3:] = reg
        H = H + np.diag(pen * tr + 1e-10)
        rhs = D.T @ (w * z)
        try:
            coef = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(H, rhs, rcond=None)[0]

        res = z - D @ coef
        sc = 1.4826 * float(np.median(np.abs(res - np.median(res)))) + 0.035
        w = (w / (1.0 + (res / (2.8 * sc)) ** 2))
        w = np.maximum(w, 1e-8)
    return coef


def _fit_auto(x, y, z, w, reg=0.008):
    m = len(z)
    if m <= 0:
        return np.zeros(6, float)
    if m >= 8:
        deg = 2
    elif m >= 3:
        deg = 1
    else:
        deg = 0
    D = _design(x, y, deg)
    c = _solve_poly(D, z, w, reg)
    out = np.zeros(6, float)
    out[:len(c)] = c
    return out


def _eval_poly(c, x, y):
    X = x / _SCALE
    Y = y / _SCALE
    return c[0] + c[1] * X + c[2] * Y + c[3] * X * X + c[4] * X * Y + c[5] * Y * Y


def _fft_estimate(T, S):
    n = T.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(float)
    c = (n - 1) * 0.5
    win = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 22.0 ** 2))
    sw = float(win.sum()) + 1e-12
    a = (T - float(np.sum(T * win) / sw)) * win
    b = (S - float(np.sum(S * win) / sw)) * win
    F = np.conj(np.fft.fft2(a)) * np.fft.fft2(b)
    C = np.fft.fftshift(np.fft.ifft2(F).real)
    mid = n // 2
    R = 11
    P = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(P), P.shape)

    def p3(l, mm, r):
        d = l - 2.0 * mm + r
        if d >= -1e-12:
            return 0.0
        return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))

    dx = float(i - R)
    dy = float(j - R)
    if 0 < i < 2 * R:
        dx += p3(P[j, i - 1], P[j, i], P[j, i + 1])
    if 0 < j < 2 * R:
        dy += p3(P[j - 1, i], P[j, i], P[j + 1, i])
    return dx, dy


def _coarse_field(pa, sa_score, pb, sb_score):
    if len(pa) < 2 or len(pb) < 2:
        return None, None

    edges = np.arange(-9.5, 9.5001, 0.5)
    centers = 0.5 * (edges[:-1] + edges[1:])
    nb = len(centers)

    gx, gy, gu, gv, gw = [], [], [], [], []
    offs = (-20.0, -10.0, 0.0, 10.0, 20.0)
    Rloc = 11.5
    Rloc2 = Rloc * Rloc
    Rb2 = (Rloc + 9.5) ** 2
    max_v2 = 8.8 ** 2

    for oy in offs:
        for ox in offs:
            cx = _C0 + ox
            cy = _C0 + oy
            da = (pa[:, 1] - cx) ** 2 + (pa[:, 0] - cy) ** 2
            ia = np.nonzero(da < Rloc2)[0]
            if ia.size == 0:
                continue
            db = (pb[:, 1] - cx) ** 2 + (pb[:, 0] - cy) ** 2
            jb = np.nonzero(db < Rb2)[0]
            if jb.size == 0:
                continue

            DX = pb[jb, 1][None, :] - pa[ia, 1][:, None]
            DY = pb[jb, 0][None, :] - pa[ia, 0][:, None]
            M = (DX * DX + DY * DY) <= max_v2
            if not np.any(M):
                continue

            W = sa_score[ia][:, None] * sb_score[jb][None, :]
            H, _, _ = np.histogram2d(
                DY[M], DX[M],
                bins=(edges, edges),
                weights=W[M]
            )
            if float(H.sum()) <= 0.0:
                continue

            Hs = nd.gaussian_filter(H, 0.75, mode='constant')
            j, i = np.unravel_index(np.argmax(Hs), Hs.shape)
            peak = float(Hs[j, i])
            mean = float(H.mean())
            qual = max(peak - 0.5 * mean, 0.05 * peak)
            if not np.isfinite(qual):
                continue

            j0, j1 = max(0, j - 2), min(nb, j + 3)
            i0, i1 = max(0, i - 2), min(nb, i + 3)
            PP = Hs[j0:j1, i0:i1]
            WW = np.maximum(PP - 0.25 * peak, 0.0)
            sww = float(WW.sum())
            if sww <= 1e-12:
                vy = centers[j]
                vx = centers[i]
            else:
                jj, ii = np.mgrid[j0:j1, i0:i1]
                vy = float(np.sum(WW * centers[jj]) / sww)
                vx = float(np.sum(WW * centers[ii]) / sww)

            gx.append(ox)
            gy.append(oy)
            gu.append(vx)
            gv.append(vy)
            gw.append(qual)

    if len(gx) < 3:
        return None, None

    x = np.asarray(gx, float)
    y = np.asarray(gy, float)
    w = np.asarray(gw, float)
    cu = _fit_auto(x, y, np.asarray(gu, float), w, reg=0.015)
    cv = _fit_auto(x, y, np.asarray(gv, float), w, reg=0.015)
    return cu, cv


def _core(sa, sb, pa, sca, pb, scb):
    cu, cv = _coarse_field(pa, sca, pb, scb)
    if cu is None:
        return _fft_estimate(sa, sb)

    schedules = (
        (30.0, 2.5, 20.0, 0.010),
        (34.0, 1.8, 18.0, 0.006),
        (36.0, 1.3, 16.0, 0.004),
    )

    for Rm, gate, sig_fit, reg in schedules:
        if len(pa) == 0 or len(pb) == 0:
            break

        ra2 = (pa[:, 1] - _C0) ** 2 + (pa[:, 0] - _C0) ** 2
        ia = np.nonzero(ra2 <= Rm * Rm)[0]
        if ia.size == 0:
            break

        rb2 = (pb[:, 1] - _C0) ** 2 + (pb[:, 0] - _C0) ** 2
        jb = np.nonzero(rb2 <= (Rm + 11.0) ** 2)[0]
        if jb.size == 0:
            break

        xr_a = pa[ia, 1] - _C0
        yr_a = pa[ia, 0] - _C0
        up = _eval_poly(cu, xr_a, yr_a)
        vp = _eval_poly(cv, xr_a, yr_a)

        DX = pb[jb, 1][None, :] - pa[ia, 1][:, None]
        DY = pb[jb, 0][None, :] - pa[ia, 0][:, None]
        D2 = (DX - up[:, None]) ** 2 + (DY - vp[:, None]) ** 2

        jmin = np.argmin(D2, axis=1)
        dmin = np.sqrt(D2[np.arange(ia.size), jmin])
        good = np.nonzero(dmin < gate)[0]
        if good.size < 4:
            break

        order = good[np.argsort(dmin[good])]
        used = np.zeros(jb.size, bool)
        ki, kj = [], []
        for q in order:
            jj = int(jmin[q])
            if not used[jj]:
                used[jj] = True
                ki.append(int(q))
                kj.append(jj)
        if len(ki) < 4:
            break

        ki = np.asarray(ki, int)
        kj = np.asarray(kj, int)
        ai = ia[ki]
        bi = jb[kj]

        xA = pa[ai, 1]
        yA = pa[ai, 0]
        du = pb[bi, 1] - xA
        dv = pb[bi, 0] - yA
        dd = dmin[ki]

        xr = xA - _C0
        yr = yA - _C0
        r2 = xr * xr + yr * yr
        sp_sig = sig_fit if len(ai) >= 10 else max(sig_fit, 23.0)

        w = np.sqrt(sca[ai] * scb[bi])
        w *= np.exp(-r2 / (2.0 * sp_sig * sp_sig))
        w *= np.exp(-(dd / (1.15 * gate)) ** 2)

        cu = _fit_auto(xr, yr, du, w, reg=reg)
        cv = _fit_auto(xr, yr, dv, w, reg=reg)

    m2 = 8.25 / (_SCALE * _SCALE)
    u = float(cu[0] + (cu[3] + cu[5]) * m2)
    v = float(cv[0] + (cv[3] + cv[5]) * m2)

    if not (np.isfinite(u) and np.isfinite(v)) or np.hypot(u, v) > 9.8:
        return _fft_estimate(sa, sb)
    return u, v


def estimate(A, B, G):
    sa, sb = _prep(A, B, G)
    pa, sca = _detect(sa)
    pb, scb = _detect(sb)

    u1, v1 = _core(sa, sb, pa, sca, pb, scb)
    u2, v2 = _core(sb, sa, pb, scb, pa, sca)

    u = 0.5 * (u1 - u2)
    v = 0.5 * (v1 - v2)

    if not (np.isfinite(u) and np.isfinite(v)):
        fu, fv = _fft_estimate(sa, sb)
        bu, bv = _fft_estimate(sb, sa)
        u = 0.5 * (fu - bu)
        v = 0.5 * (fv - bv)
    return float(u), float(v)
