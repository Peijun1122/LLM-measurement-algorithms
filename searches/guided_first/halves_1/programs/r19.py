import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    d = np.asarray(I, float) - np.asarray(G, float)
    p = nd.gaussian_filter(d, 0.55, mode='nearest')
    h = p - nd.gaussian_filter(p, 3.0, mode='nearest')
    med = float(np.median(h))
    sig = 1.4826 * float(np.median(np.abs(h - med))) + 1e-9
    return np.clip((h - med) / sig, -25.0, 25.0)


def _count_particles(a):
    sm = nd.gaussian_filter(a, 0.7, mode='nearest')
    mx = nd.maximum_filter(sm, size=3, mode='nearest')
    ys, xs = np.nonzero((sm == mx) & (sm > 3.0))
    if len(xs) == 0:
        return 0
    r2 = (xs - 63.5) ** 2 + (ys - 63.5) ** 2
    return int(np.count_nonzero(r2 <= 24.0 ** 2))


def _subpix(C, j, i):
    n = C.shape[0]
    c0 = C[j, i]
    dx = dy = 0.0
    if 0 < i < n - 1:
        d = C[j, i - 1] - 2.0 * c0 + C[j, i + 1]
        if d < -1e-9:
            dx = 0.5 * (C[j, i - 1] - C[j, i + 1]) / d
    if 0 < j < n - 1:
        d = C[j - 1, i] - 2.0 * c0 + C[j + 1, i]
        if d < -1e-9:
            dy = 0.5 * (C[j - 1, i] - C[j + 1, i]) / d
    return float(np.clip(dx, -0.5, 0.5)), float(np.clip(dy, -0.5, 0.5))


def _extract(C, R, limit):
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    mask = (xx * xx + yy * yy) <= (limit * limit)
    vals = C[mask]
    if vals.size == 0:
        return 0.0, 0.0, 0.0

    bg = float(np.median(vals))
    mad = 1.4826 * float(np.median(np.abs(vals - bg))) + 1e-12
    Cm = np.where(mask, C, -1e18)
    top = float(np.max(Cm))
    hmax = top - bg
    if hmax <= 1e-9:
        return 0.0, 0.0, 0.0

    z = hmax / mad
    mx = nd.maximum_filter(Cm, size=3, mode='nearest')
    thr = bg + max(2.9 * mad, 0.44 * hmax)
    cand = np.argwhere((Cm == mx) & mask & (Cm > thr))

    if len(cand) == 0:
        ij = np.argwhere(mask)
        k = int(np.argmax(Cm[mask]))
        jj, ii = int(ij[k, 0]), int(ij[k, 1])
        dx, dy = _subpix(C, jj, ii)
        q = (max(hmax, 0.0) ** 1.35) * min(1.0, max(z, 0.0) / 4.0)
        return float(ii - R + dx), float(jj - R + dy), float(q)

    order = np.argsort(C[cand[:, 0], cand[:, 1]])[::-1]
    chosen = []
    for o in order:
        jj, ii = int(cand[o, 0]), int(cand[o, 1])
        if len(chosen) >= 4:
            break
        ok = True
        for (j0, i0, _) in chosen:
            if (jj - j0) ** 2 + (ii - i0) ** 2 < 2.6 ** 2:
                ok = False
                break
        if ok:
            chosen.append((jj, ii, float(C[jj, ii] - bg)))

    sw = sx = sy = 0.0
    for jj, ii, hh in chosen:
        if hh <= 1e-9:
            continue
        dx, dy = _subpix(C, jj, ii)
        wt = hh ** 1.35
        sx += wt * (ii - R + dx)
        sy += wt * (jj - R + dy)
        sw += wt

    if sw <= 1e-12:
        return 0.0, 0.0, 0.0
    q = sw * min(1.0, max(z, 0.0) / 4.0)
    return float(sx / sw), float(sy / sw), float(q)


def _extract_info(C, R, limit):
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    mask = (xx * xx + yy * yy) <= (limit * limit)
    vals = C[mask]
    if vals.size == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    bg = float(np.median(vals))
    mad = 1.4826 * float(np.median(np.abs(vals - bg))) + 1e-12
    Cm = np.where(mask, C, -1e18)
    top = float(np.max(Cm))
    hmax = top - bg
    if hmax <= 1e-9:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    z = float(hmax / mad)
    mx = nd.maximum_filter(Cm, size=3, mode='nearest')
    thr = bg + max(2.8 * mad, 0.38 * hmax)
    cand = np.argwhere((Cm == mx) & mask & (Cm > thr))

    if len(cand) == 0:
        ij = np.argwhere(mask)
        k = int(np.argmax(Cm[mask]))
        jj, ii = int(ij[k, 0]), int(ij[k, 1])
        dx, dy = _subpix(C, jj, ii)
        q = (max(hmax, 0.0) ** 1.30) * min(1.0, max(z, 0.0) / 4.0)
        return float(ii - R + dx), float(jj - R + dy), float(q), 0.0, z

    order = np.argsort(C[cand[:, 0], cand[:, 1]])[::-1]
    chosen = []
    for o in order:
        jj, ii = int(cand[o, 0]), int(cand[o, 1])
        if len(chosen) >= 5:
            break
        ok = True
        for (j0, i0, _) in chosen:
            if (jj - j0) ** 2 + (ii - i0) ** 2 < 2.5 ** 2:
                ok = False
                break
        if ok:
            chosen.append((jj, ii, float(C[jj, ii] - bg)))

    sw = sx = sy = 0.0
    pts = []
    for jj, ii, hh in chosen:
        ww = max(hh - 0.35 * mad, 0.0)
        if ww <= 1e-9:
            continue
        dx, dy = _subpix(C, jj, ii)
        wt = ww ** 1.22
        pu = float(ii - R + dx)
        pv = float(jj - R + dy)
        pts.append((wt, pu, pv))
        sx += wt * pu
        sy += wt * pv
        sw += wt

    if sw <= 1e-12:
        ij = np.argwhere(mask)
        k = int(np.argmax(Cm[mask]))
        jj, ii = int(ij[k, 0]), int(ij[k, 1])
        dx, dy = _subpix(C, jj, ii)
        q = 0.2 * (max(hmax, 0.0) ** 1.30) * min(1.0, max(z, 0.0) / 4.0)
        return float(ii - R + dx), float(jj - R + dy), float(q), 0.0, z

    cu = float(sx / sw)
    cv = float(sy / sw)
    sp = 0.0
    for wt, pu, pv in pts:
        sp += wt * ((pu - cu) ** 2 + (pv - cv) ** 2)
    sp = float(np.sqrt(max(sp / sw, 0.0)))
    q = sw * min(1.0, max(z, 0.0) / 4.0)
    return cu, cv, float(q), sp, z


def _make_weight(W):
    c = 0.5 * (W - 1)
    yy, xx = np.mgrid[:W, :W].astype(float)
    s = W / 3.6
    return np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * s * s))


def _weight_var(W):
    w = _make_weight(W)
    c = 0.5 * (W - 1)
    yy, xx = np.mgrid[:W, :W].astype(float)
    sw = float(w.sum()) + 1e-12
    vx = float((w * (xx - c) ** 2).sum() / sw)
    vy = float((w * (yy - c) ** 2).sum() / sw)
    return vx, vy


def _run_grid(a, b, centers, W, R, Nfft, limit):
    K = len(centers)
    W2 = W // 2
    M = W + 2 * R
    hm = M // 2
    w = _make_weight(W)
    sw = float(w.sum()) + 1e-12

    wp = np.zeros((Nfft, Nfft), float)
    wp[:W, :W] = w[::-1, ::-1]
    FW = np.fft.rfft2(wp)

    PA = np.zeros((K, Nfft, Nfft), float)
    PB = np.zeros((K, Nfft, Nfft), float)
    PB2 = np.zeros((K, Nfft, Nfft), float)
    SA2 = np.zeros(K, float)
    valid = np.zeros(K, bool)

    for k, (cx, cy) in enumerate(centers):
        cx = int(round(cx))
        cy = int(round(cy))
        ax0, ay0 = cx - W2, cy - W2
        bx0, by0 = cx - hm, cy - hm
        if (ax0 < 0 or ay0 < 0 or ax0 + W > a.shape[1] or ay0 + W > a.shape[0] or
                bx0 < 0 or by0 < 0 or bx0 + M > b.shape[1] or by0 + M > b.shape[0]):
            continue

        A = a[ay0:ay0 + W, ax0:ax0 + W]
        B = b[by0:by0 + M, bx0:bx0 + M]
        am = float((w * A).sum()) / sw
        Ac = A - am
        A0 = w * Ac
        sa2 = float((w * Ac * Ac).sum())
        if sa2 <= 1e-12:
            continue

        PA[k, :W, :W] = A0[::-1, ::-1]
        PB[k, :M, :M] = B
        PB2[k, :M, :M] = B * B
        SA2[k] = sa2
        valid[k] = True

    FA = np.fft.rfft2(PA)
    FB = np.fft.rfft2(PB)
    FB2 = np.fft.rfft2(PB2)

    Nconv = np.fft.irfft2(FB * FA, s=(Nfft, Nfft))
    S1 = np.fft.irfft2(FB * FW[None, :, :], s=(Nfft, Nfft))
    S2 = np.fft.irfft2(FB2 * FW[None, :, :], s=(Nfft, Nfft))

    sl = slice(W - 1, W + 2 * R)
    Nconv = Nconv[:, sl, sl]
    S1 = S1[:, sl, sl]
    S2 = S2[:, sl, sl]

    Bvar = np.maximum(S2 - (S1 * S1) / sw, 0.0)
    den = np.sqrt(SA2[:, None, None] * Bvar + 1e-12)
    C = Nconv / den

    Us = np.zeros(K, float)
    Vs = np.zeros(K, float)
    Qs = np.zeros(K, float)
    for k in range(K):
        if not valid[k]:
            continue
        ru, rv, q = _extract(C[k], R, limit)
        Us[k] = ru
        Vs[k] = rv
        Qs[k] = q
    return Us, Vs, Qs


def _corr_single(a, b, W, dx0, dy0, R, Nfft, limit):
    # Even-sized patches centred exactly between pixels 63 and 64.
    c0 = 64
    W2 = W // 2
    M = W + 2 * R
    hm = M // 2
    M2 = M // 2

    ax0 = c0 - W2
    ay0 = c0 - W2
    bx0 = c0 + int(dx0) - M2
    by0 = c0 + int(dy0) - M2
    if (ax0 < 0 or ay0 < 0 or ax0 + W > a.shape[1] or ay0 + W > a.shape[0] or
            bx0 < 0 or by0 < 0 or bx0 + M > b.shape[1] or by0 + M > b.shape[0]):
        return float(dx0), float(dy0), 0.0, 0.0, 0.0

    w = _make_weight(W)
    sw = float(w.sum()) + 1e-12
    A = a[ay0:ay0 + W, ax0:ax0 + W]
    B = b[by0:by0 + M, bx0:bx0 + M]

    am = float((w * A).sum()) / sw
    Ac = A - am
    A0 = w * Ac
    sa2 = float((w * Ac * Ac).sum())
    if sa2 <= 1e-12:
        return float(dx0), float(dy0), 0.0, 0.0, 0.0

    PA = np.zeros((Nfft, Nfft), float)
    PB = np.zeros((Nfft, Nfft), float)
    PB2 = np.zeros((Nfft, Nfft), float)
    WP = np.zeros((Nfft, Nfft), float)

    PA[:W, :W] = A0[::-1, ::-1]
    PB[:M, :M] = B
    PB2[:M, :M] = B * B
    WP[:W, :W] = w[::-1, ::-1]

    FA = np.fft.rfft2(PA)
    FB = np.fft.rfft2(PB)
    FB2 = np.fft.rfft2(PB2)
    FW = np.fft.rfft2(WP)

    Nconv = np.fft.irfft2(FB * FA, s=(Nfft, Nfft))
    S1 = np.fft.irfft2(FB * FW, s=(Nfft, Nfft))
    S2 = np.fft.irfft2(FB2 * FW, s=(Nfft, Nfft))

    sl = slice(W - 1, W + 2 * R)
    Nconv = Nconv[sl, sl]
    S1 = S1[sl, sl]
    S2 = S2[sl, sl]

    Bvar = np.maximum(S2 - (S1 * S1) / sw, 0.0)
    C = Nconv / np.sqrt(sa2 * Bvar + 1e-12)
    ru, rv, q, sp, z = _extract_info(C, R, limit)
    return float(dx0 + ru), float(dy0 + rv), q, sp, z


def _direct_central(a, b, npart):
    u1, v1, q1, sp1, z1 = _corr_single(a, b, 48, 0, 0, 9, 128, 9.2)
    u1 = float(np.clip(u1, -9.0, 9.0))
    v1 = float(np.clip(v1, -9.0, 9.0))
    dx0 = int(round(u1))
    dy0 = int(round(v1))

    u2, v2, q2, sp2, z2 = _corr_single(a, b, 32, dx0, dy0, 4, 80, 4.5)
    u2 = float(np.clip(u2, -9.2, 9.2))
    v2 = float(np.clip(v2, -9.2, 9.2))
    dx0 = int(round(u2))
    dy0 = int(round(v2))

    if npart >= 36:
        Wd, Nf = 24, 64
    elif npart >= 14:
        Wd, Nf = 28, 64
    else:
        Wd, Nf = 32, 80

    du, dv, qd, spd, zd = _corr_single(a, b, Wd, dx0, dy0, 4, Nf, 4.5)
    if not np.isfinite(du + dv) or qd <= 1e-12:
        return float(u2), float(v2), float(q2), 0.0, float(z2), Wd
    return float(du), float(dv), float(qd), float(spd), float(zd), Wd


def _phi(X, Y, quad=True):
    xx = (np.asarray(X, float) - 63.5) / 20.0
    yy = (np.asarray(Y, float) - 63.5) / 20.0
    if quad:
        return np.stack([np.ones_like(xx), xx, yy,
                         xx * xx, xx * yy, yy * yy], axis=-1)
    return np.stack([np.ones_like(xx), xx, yy], axis=-1)


def _pad6(c):
    c = np.asarray(c, float)
    out = np.zeros(6)
    out[:min(6, c.size)] = c[:6]
    return out


def _eval6(c, X, Y):
    c = _pad6(c)
    xx = (np.asarray(X, float) - 63.5) / 20.0
    yy = (np.asarray(Y, float) - 63.5) / 20.0
    return (c[0] + c[1] * xx + c[2] * yy +
            c[3] * xx * xx + c[4] * xx * yy + c[5] * yy * yy)


def _fit_field(X, Y, U, V, Q, quad, h):
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    Q = np.maximum(np.asarray(Q, float), 0.0)
    phi = _phi(X, Y, quad)
    kpar = phi.shape[1]

    r2 = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    base = np.exp(-r2 / (2.0 * h * h)) * Q
    if float(base.sum()) <= 1e-12:
        return np.zeros(kpar), np.zeros(kpar), 0.0
    base = base + 1e-10

    w = base.copy()
    cu = np.zeros(kpar)
    cv = np.zeros(kpar)

    for it in range(4):
        H = phi.T @ (phi * w[:, None])
        bu = phi.T @ (w * U)
        bv = phi.T @ (w * V)
        avg = float(np.trace(H)) / float(kpar) + 1e-12

        reg = np.zeros(kpar)
        if kpar > 1:
            reg[1:3] = 2.0e-3 * avg
        if kpar > 3:
            reg[3:] = 1.2e-2 * avg
        Hr = H + np.diag(reg + 1e-9 * avg)

        try:
            cu = np.linalg.solve(Hr, bu)
            cv = np.linalg.solve(Hr, bv)
        except Exception:
            cu = np.linalg.lstsq(Hr, bu, rcond=None)[0]
            cv = np.linalg.lstsq(Hr, bv, rcond=None)[0]

        if it == 3:
            break

        pu = phi @ cu
        pv = phi @ cv
        rho = np.sqrt((U - pu) ** 2 + (V - pv) ** 2)
        good = base > 1e-7
        if np.count_nonzero(good) >= 2:
            sc = 1.4826 * float(np.median(rho[good]))
        else:
            sc = 0.5
        sc = max(0.30, sc)
        w = base / (1.0 + (rho / (2.4 * sc)) ** 2)

    return cu, cv, float(base.sum())


def _eval_field(coeff, X, Y):
    quad = len(coeff) >= 6
    phi = _phi(X, Y, quad)
    return phi @ coeff


def _center_mean(cu, cv):
    if len(cu) >= 6:
        mx2 = 8.25 / 400.0
        return float(cu[0] + (cu[3] + cu[5]) * mx2), \
               float(cv[0] + (cv[3] + cv[5]) * mx2)
    return float(cu[0]), float(cv[0])


def _global_corr(a, b):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    r2 = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    wa = np.exp(-r2 / (2.0 * 26.0 ** 2))
    aa = (a - float(a.mean())) * wa
    bb = b - float(b.mean())
    C = np.fft.fftshift(
        np.real(np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)))
    )
    c = n // 2
    R = 9
    S = C[c - R:c + R + 1, c - R:c + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    iy, ix = j + c - R, i + c - R
    p0 = C[iy, ix]
    dx = dy = 0.0
    qx = C[iy, ix - 1] - 2.0 * p0 + C[iy, ix + 1]
    qy = C[iy - 1, ix] - 2.0 * p0 + C[iy + 1, ix]
    if qx < -1e-12:
        dx = 0.5 * (C[iy, ix - 1] - C[iy, ix + 1]) / qx
    if qy < -1e-12:
        dy = 0.5 * (C[iy - 1, ix] - C[iy + 1, ix]) / qy
    return float(np.clip(ix - c + dx, -9.0, 9.0)), \
           float(np.clip(iy - c + dy, -9.0, 9.0))


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)
    npart = _count_particles(a)

    # Stable multi-pass local-correlation field (strong for shear/vortices).
    ax = [38, 51, 64, 77, 90]
    coarse_centers = [(x, y) for y in ax for x in ax]
    Uc, Vc, Qc = _run_grid(a, b, coarse_centers, W=35, R=9, Nfft=96, limit=8.8)
    Xc = np.array([p[0] for p in coarse_centers], float)
    Yc = np.array([p[1] for p in coarse_centers], float)

    nqc = int(np.count_nonzero(Qc > 1e-5))
    if nqc >= 9:
        c0u, c0v, _ = _fit_field(Xc, Yc, Uc, Vc, Qc, quad=True, h=34.0)
    elif nqc >= 4:
        c0u, c0v, _ = _fit_field(Xc, Yc, Uc, Vc, Qc, quad=False, h=34.0)
    else:
        gu, gv = _global_corr(a, b)
        c0u = np.array([gu, 0.0, 0.0])
        c0v = np.array([gv, 0.0, 0.0])

    Yall, Xall = np.mgrid[:a.shape[0], :a.shape[1]].astype(float)
    Xclip = np.clip(Xall, 63.5 - 20.0 * 1.55, 63.5 + 20.0 * 1.55)
    Yclip = np.clip(Yall, 63.5 - 20.0 * 1.55, 63.5 + 20.0 * 1.55)
    u0 = np.clip(_eval_field(c0u, Xclip, Yclip), -9.2, 9.2)
    v0 = np.clip(_eval_field(c0v, Xclip, Yclip), -9.2, 9.2)

    bspl = nd.spline_filter(b, order=3, mode='nearest')
    b1 = nd.map_coordinates(bspl, [Yall + v0, Xall + u0], order=3,
                            mode='nearest', prefilter=False)

    if npart >= 36:
        Wm, Wf, hf = 21, 17, 15.0
    elif npart >= 14:
        Wm, Wf, hf = 25, 21, 19.0
    else:
        Wm, Wf, hf = 31, 27, 24.0

    fm_ax = [46, 52, 58, 64, 70, 76, 82]
    fine_centers = [(x, y) for y in fm_ax for x in fm_ax]
    Xf = np.array([p[0] for p in fine_centers], float)
    Yf = np.array([p[1] for p in fine_centers], float)

    Nm = 64 if Wm <= 25 else 96
    Um, Vm, Qm = _run_grid(a, b1, fine_centers, W=Wm, R=5,
                           Nfft=Nm, limit=4.6)
    nqm = int(np.count_nonzero(Qm > 1e-5))
    cmu, cmv, _ = _fit_field(Xf, Yf, Um, Vm, Qm,
                             quad=(nqm >= 14), h=21.0)
    c0u = _pad6(c0u)
    c0v = _pad6(c0v)
    cmu = _pad6(cmu)
    cmv = _pad6(cmv)
    ctu = c0u + cmu
    ctv = c0v + cmv

    Xc2 = np.clip(Xall, 63.5 - 20.0 * 1.35, 63.5 + 20.0 * 1.35)
    Yc2 = np.clip(Yall, 63.5 - 20.0 * 1.35, 63.5 + 20.0 * 1.35)
    u1 = np.clip(_eval6(ctu, Xc2, Yc2), -9.2, 9.2)
    v1 = np.clip(_eval6(ctv, Xc2, Yc2), -9.2, 9.2)
    b2 = nd.map_coordinates(bspl, [Yall + v1, Xall + u1], order=3,
                            mode='nearest', prefilter=False)

    Uf, Vf, Qf = _run_grid(a, b2, fine_centers, W=Wf, R=4,
                           Nfft=64, limit=3.6)

    bu = _eval6(ctu, Xf, Yf)
    bv = _eval6(ctv, Xf, Yf)
    Ut = bu + Uf
    Vt = bv + Vf

    r2f = (Xf - 63.5) ** 2 + (Yf - 63.5) ** 2
    ngood = int(np.count_nonzero((Qf > 1e-4) & (r2f <= 26.0 ** 2)))
    use_quad = ngood >= 12

    fcu, fcv, _ = _fit_field(Xf, Yf, Ut, Vt, Qf, quad=use_quad, h=hf)
    fcu = _pad6(fcu)
    fcv = _pad6(fcv)
    fu, fv = _center_mean(fcu, fcv)

    au0, av0 = _center_mean(c0u, c0v)
    au1, av1 = _center_mean(cmu, cmv)
    fu0, fv0 = au0 + au1, av0 + av1
    alpha = float(np.clip((ngood - 3.0) / 6.0, 0.0, 1.0))
    if ngood < 9 and np.hypot(fu - fu0, fv - fu0 * 0.0 - fv0) > 2.5:
        alpha *= 0.5

    ans_u = alpha * fu + (1.0 - alpha) * fu0
    ans_v = alpha * fv + (1.0 - alpha) * fv0

    # Direct centre-weighted multi-pass ZNCC: low variance when the local
    # flow is smooth enough for a single symmetric patch.
    du, dv, qd, spd, zd, Wd = _direct_central(a, b, npart)

    # Correct smooth quadratic curvature from the direct patch to the
    # central 10x10 mean.  Suppress the correction in strongly curved regions.
    curv_u = np.hypot(ctu[3], ctu[5])
    curv_v = np.hypot(ctv[3], ctv[5])
    curv = float(max(curv_u, curv_v, 0.5 * np.hypot(ctu[4], ctv[4])))
    if curv < 2.8:
        vx, vy = _weight_var(Wd)
        cud = ctu[3] * vx + ctu[5] * vy
        cvd = ctv[3] * vx + ctv[5] * vy
        m2 = 8.25
        cu_corr = (cud - ctu[3] * m2 - ctu[5] * m2) / 400.0
        cv_corr = (cvd - ctv[3] * m2 - ctv[5] * m2) / 400.0
        du = du - float(np.clip(cu_corr, -0.50, 0.50))
        dv = dv - float(np.clip(cv_corr, -0.50, 0.50))

    # Blend only when direct and local-field estimates agree and curvature is low.
    diff = float(np.hypot(du - ans_u, dv - ans_v))
    agree = float(np.exp(-(diff / 0.90) ** 2))
    gate_z = float(np.clip((zd - 2.0) / 3.0, 0.0, 1.0))
    wd = 0.68 * agree * (0.50 + 0.50 * gate_z)
    wd *= 1.0 / (1.0 + (curv / 2.5) ** 2)
    if spd > 1.2:
        wd *= 0.65
    if ngood < 8:
        wd *= 1.15
    wd = float(np.clip(wd, 0.0, 0.78))

    ans_u = (1.0 - wd) * ans_u + wd * du
    ans_v = (1.0 - wd) * ans_v + wd * dv
    return float(np.clip(ans_u, -9.2, 9.2)), \
           float(np.clip(ans_v, -9.2, 9.2))
