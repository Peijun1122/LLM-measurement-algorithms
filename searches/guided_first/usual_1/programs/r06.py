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
    vb = np.maximum(sb2 - (sb * sb) / sw, 1e-12 * np.maximum(sb2, 1.0))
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


def _correlation_estimate(PA, PB):
    n = PA.shape[0]
    FPB = np.fft.fft2(PB)
    FPB2 = np.fft.fft2(PB * PB)
    wins = {48: _make_window(n, 48), 36: _make_window(n, 36), 26: _make_window(n, 26)}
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
        b = nd.map_coordinates(PBsp, [yy + dy, xx + dx], order=3, mode='nearest', prefilter=False)
        bc = b - float((w * b).sum() / sw)
        vb = float((w * bc * bc).sum())
        if vb <= 1e-20:
            return -2.0
        return float((w * ac * bc).sum() / np.sqrt(va * vb))

    def quadratic_vertex(u0, v0, h):
        vals = np.empty((3, 3), float)
        for iy, oy in enumerate((-h, 0.0, h)):
            for ix, ox in enumerate((-h, 0.0, h)):
                vals[iy, ix] = corr_at(u0 + ox, v0 + oy)
        oy, ox = np.meshgrid((-h, 0.0, h), (-h, 0.0, h), indexing='ij')
        x, y, z = ox.ravel(), oy.ravel(), vals.ravel()
        M = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
        coef, *_ = np.linalg.lstsq(M, z, rcond=None)
        _, cx, cy, cxx, cxy, cyy = coef
        H = np.array([[2.0 * cxx, cxy], [cxy, 2.0 * cyy]])
        det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
        if det <= 1e-12 or H[0, 0] >= 0 or H[1, 1] >= 0:
            return 0.0, 0.0, False
        sol = np.linalg.solve(H, np.array([-cx, -cy]))
        return float(np.clip(sol[0], -1.15 * h, 1.15 * h)), float(np.clip(sol[1], -1.15 * h, 1.15 * h)), True

    u, v = float(bu), float(bv)
    for h in (0.5, 0.25):
        cur = corr_at(u, v)
        du, dv, ok = quadratic_vertex(u, v, h)
        if ok:
            un, vn = u + du, v + dv
            if corr_at(un, vn) > cur:
                u, v = un, vn
    return float(np.clip(u, -10.0, 10.0)), float(np.clip(v, -10.0, 10.0))


def _detect_particles(P, cx, cy, maxr, thr=1.65):
    n = P.shape[0]
    mx = nd.maximum_filter(P, size=3, mode='nearest')
    mask = (P == mx) & (P > thr)
    mask[:2, :] = False
    mask[-2:, :] = False
    mask[:, :2] = False
    mask[:, -2:] = False
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.empty(0), np.empty(0), np.empty(0)
    r2 = (xs - cx) ** 2 + (ys - cy) ** 2
    keep = r2 < maxr * maxr
    ys, xs = ys[keep], xs[keep]
    if len(ys) == 0:
        return np.empty(0), np.empty(0), np.empty(0)
    amp = P[ys, xs].copy()
    if len(ys) > 260:
        order = np.argsort(amp)[::-1][:260]
        ys, xs, amp = ys[order], xs[order], amp[order]

    dy = np.arange(-1, 2)
    dx = np.arange(-1, 2)
    Yidx = ys[:, None, None] + dy[None, :, None]
    Xidx = xs[:, None, None] + dx[None, None, :]
    patch = P[Yidx, Xidx].reshape(len(ys), 9)

    yy = np.repeat(dy, 3).astype(float)
    xx = np.tile(dx, 3).astype(float)
    M = np.column_stack([np.ones(9), xx, yy, xx * xx, xx * yy, yy * yy])
    pinv = np.linalg.pinv(M)
    coef = patch @ pinv.T
    cx1, cx2, cy1 = coef[:, 1], coef[:, 2], coef[:, 4]
    cxx, cyy = coef[:, 3], coef[:, 5]
    a = 2.0 * cxx
    b = cy1
    d = 2.0 * cyy
    det = a * d - b * b
    ox = np.zeros(len(ys))
    oy = np.zeros(len(ys))
    good = (det > 1e-6) & (a < 0) & (d < 0)
    if np.any(good):
        ox[good] = np.clip((-d[good] * cx1[good] + b[good] * cy1[good]) / det[good], -0.75, 0.75)
        oy[good] = np.clip((-a[good] * cy1[good] + b[good] * cx1[good]) / det[good], -0.75, 0.75)
    return xs.astype(float) + ox, ys.astype(float) + oy, amp


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]
    cx = cy = (n - 1) / 2.0

    def prep(I):
        D = I - G
        P = nd.gaussian_filter(D, 0.55) - nd.gaussian_filter(D, 3.2)
        med = float(np.median(P))
        sc = 1.4826 * float(np.median(np.abs(P - med))) + 1e-9
        return (P - med) / sc

    PA = prep(A)
    PB = prep(B)
    u_base, v_base = _correlation_estimate(PA, PB)

    # Particle peak detection, then central pair-displacement voting.
    xA, yA, aA = _detect_particles(PA, cx, cy, 35.0)
    xB, yB, aB = _detect_particles(PB, cx, cy, 46.0)
    if len(xA) < 3 or len(xB) < 3:
        return u_base, v_base

    dxm = xB[None, :] - xA[:, None]
    dym = yB[None, :] - yA[:, None]
    disp2 = dxm * dxm + dym * dym
    valid = (disp2 < 104.0) & (np.abs(dxm) < 9.9) & (np.abs(dym) < 9.9)
    if not np.any(valid):
        return u_base, v_base

    midx = 0.5 * (xA[:, None] + xB[None, :]) - cx
    midy = 0.5 * (yA[:, None] + yB[None, :]) - cy
    spatial = np.exp(-(midx * midx + midy * midy) / (2.0 * 12.5 * 12.5))
    wamp = np.sqrt(np.clip(aA[:, None], 0.05, 20.0) * np.clip(aB[None, :], 0.05, 20.0))
    pw = spatial * wamp * valid

    NBIN = 0.5
    NGRID = 41
    ix = np.rint((dxm + 10.0) / NBIN).astype(int)
    iy = np.rint((dym + 10.0) / NBIN).astype(int)
    ix = np.clip(ix, 0, NGRID - 1)
    iy = np.clip(iy, 0, NGRID - 1)
    hist = np.zeros((NGRID, NGRID), float)
    selv = valid
    np.add.at(hist, (iy[selv], ix[selv]), pw[selv])
    if hist.sum() <= 0:
        return u_base, v_base
    hs = nd.gaussian_filter(hist, 1.0)
    pj, pi = np.unravel_index(np.argmax(hs), hs.shape)
    hmax = float(hs[pj, pi])
    peak_ratio = hmax / (float(hist.sum()) / (NGRID * NGRID) + 1e-12)
    up = -10.0 + pi * NBIN
    vp = -10.0 + pj * NBIN

    near = valid & (np.abs(dxm - up) < 1.5) & (np.abs(dym - vp) < 1.5)
    if np.any(near):
        dn2 = (dxm - up) ** 2 + (dym - vp) ** 2
        wref = pw[near] * np.exp(-dn2[near] / (2.0 * 0.8 * 0.8))
        if wref.sum() > 0:
            up = float((wref * dxm[near]).sum() / wref.sum())
            vp = float((wref * dym[near]).sum() / wref.sum())

    P_u = np.array([up, 0.0, 0.0], float)
    P_v = np.array([vp, 0.0, 0.0], float)
    n_match = 0
    n_inner = 0
    med_res = 9.0

    for it in range(2):
        xn_all = (xA - cx) / 16.0
        yn_all = (yA - cy) / 16.0
        U = P_u[0] + P_u[1] * xn_all + P_u[2] * yn_all
        V = P_v[0] + P_v[1] * xn_all + P_v[2] * yn_all
        r2a = (xA - cx) ** 2 + (yA - cy) ** 2
        sa = r2a < 32.0 * 32.0
        if np.sum(sa) < 2:
            break
        xa = xA[sa]
        ya = yA[sa]
        aa = aA[sa]
        ua_pred = U[sa]
        va_pred = V[sa]

        ddx = xB[None, :] - (xa[:, None] + ua_pred[:, None])
        ddy = yB[None, :] - (ya[:, None] + va_pred[:, None])
        D2 = ddx * ddx + ddy * ddy
        jb = np.argmin(D2, axis=1)
        dmin2 = D2[np.arange(len(xa)), jb]
        ia_back = np.argmin(D2, axis=0)
        mutual = ia_back[jb] == np.arange(len(xa))
        gate = 1.8 if it == 0 else 1.25
        keep = mutual & (dmin2 < gate * gate)
        if np.sum(keep) < 3:
            break

        xk = xa[keep]
        yk = ya[keep]
        ak = aa[keep]
        jk = jb[keep]
        dm2 = dmin2[keep]
        ub = xB[jk] - xk
        vb = yB[jk] - yk

        r2 = (xk - cx) ** 2 + (yk - cy) ** 2
        w0 = (np.exp(-r2 / (2.0 * 14.0 * 14.0))
              * np.sqrt(np.clip(ak, 0.05, 20.0) * np.clip(aB[jk], 0.05, 20.0))
              * np.exp(-dm2 / (2.0 * 0.65 * 0.65)))
        Xd = np.column_stack([np.ones(len(xk)), (xk - cx) / 16.0, (yk - cy) / 16.0])
        w = w0.copy()
        cu = P_u.copy()
        cv = P_v.copy()
        for _ in range(3):
            sw = float(w.sum()) + 1e-12
            H = (Xd * w[:, None]).T @ Xd
            H += np.diag([1e-8, 1.5e-3, 1.5e-3]) * sw + 1e-10 * np.eye(3)
            ru = ub - Xd @ cu
            rv = vb - Xd @ cv
            try:
                cu = np.linalg.solve(H, Xd.T @ (w * ub))
                cv = np.linalg.solve(H, Xd.T @ (w * vb))
            except np.linalg.LinAlgError:
                break
            res = np.hypot(ub - Xd @ cu, vb - Xd @ cv)
            sc = 1.4826 * float(np.median(res)) + 1e-9
            sc = float(np.clip(sc, 0.12, 1.2))
            w = w0 / (1.0 + (res / (2.0 * sc)) ** 2)
        if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
            break
        P_u, P_v = cu, cv
        n_match = int(len(xk))
        n_inner = int(np.sum(r2 < 18.0 * 18.0))
        med_res = float(np.median(np.hypot(ub - Xd @ cu, vb - Xd @ cv)))

    u_tr = float(P_u[0])
    v_tr = float(P_v[0])
    close_base = np.hypot(u_tr - u_base, v_tr - v_base)
    close_vote = np.hypot(u_tr - up, v_tr - vp)

    if (n_match >= 5 and n_inner >= 2 and peak_ratio > 1.75 and
            med_res < 0.85 and close_base < 2.8 and close_vote < 2.5 and
            np.isfinite(u_tr) and np.isfinite(v_tr) and
            abs(u_tr) < 10.0 and abs(v_tr) < 10.0):
        return u_tr, v_tr
    return u_base, v_base
