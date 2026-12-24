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
    n = 2 * R + 1
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    rr2 = xx * xx + yy * yy
    mask = rr2 <= (limit * limit)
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
    thr = bg + max(2.9 * mad, 0.33 * hmax)
    cand = np.argwhere((Cm == mx) & mask & (Cm > thr))
    if len(cand) == 0:
        cand = np.argwhere(Cm == top)

    # Keep only the strongest raw maxima before computing integrated masses.
    hs = C[cand[:, 0], cand[:, 1]]
    if len(cand) > 12:
        keep = np.argsort(hs)[::-1][:12]
        cand = cand[keep]

    # Gaussian integration kernel around each maximum. Its width matches the
    # expected correlation width of 2-3 pixel particles; isolated noise spikes
    # are strongly down-weighted relative to broad genuine correlation lobes.
    ksel = rr2 <= 2.35 ** 2
    kx = xx[ksel].astype(float)
    ky = yy[ksel].astype(float)
    kw = np.exp(-(kx * kx + ky * ky) / (2.0 * 1.15 ** 2))
    ksum = float(kw.sum()) + 1e-12

    props = []
    for jj0, ii0 in cand:
        jj = int(jj0)
        ii = int(ii0)
        pts_j = np.clip(jj + ky.astype(int), 0, n - 1)
        pts_i = np.clip(ii + kx.astype(int), 0, n - 1)
        ex = C[pts_j, pts_i] - bg
        eff = float((kw * ex).sum()) / ksum
        if eff <= 0.0:
            continue
        props.append((eff, jj, ii))

    if len(props) == 0:
        ij = np.argwhere(mask)
        k = int(np.argmax(Cm[mask]))
        jj, ii = int(ij[k, 0]), int(ij[k, 1])
        dx, dy = _subpix(C, jj, ii)
        q = (max(hmax, 0.0) ** 1.35) * min(1.0, max(z, 0.0) / 4.0) * 0.15
        return float(ii - R + dx), float(jj - R + dy), float(q)

    props.sort(key=lambda t: t[0], reverse=True)

    chosen = []
    for eff, jj, ii in props:
        if len(chosen) >= 5:
            break
        ok = True
        for _, j0, i0 in chosen:
            if (jj - j0) ** 2 + (ii - i0) ** 2 < 2.55 ** 2:
                ok = False
                break
        if ok:
            chosen.append((eff, jj, ii))

    sw = sx = sy = 0.0
    for eff, jj, ii in chosen:
        dx, dy = _subpix(C, jj, ii)
        wt = eff ** 1.35
        sx += wt * (ii - R + dx)
        sy += wt * (jj - R + dy)
        sw += wt

    if sw <= 1e-12:
        return 0.0, 0.0, 0.0

    q = sw * min(1.0, max(z, 0.0) / 4.0)
    return float(sx / sw), float(sy / sw), float(q)


def _make_weight(W):
    h = W // 2
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1].astype(float)
    s = W / 3.6
    return np.exp(-(xx * xx + yy * yy) / (2.0 * s * s))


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


def _phi(X, Y, quad=True):
    xx = (np.asarray(X, float) - 63.5) / 20.0
    yy = (np.asarray(Y, float) - 63.5) / 20.0
    if quad:
        return np.stack([np.ones_like(xx), xx, yy,
                         xx * xx, xx * yy, yy * yy], axis=-1)
    return np.stack([np.ones_like(xx), xx, yy], axis=-1)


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

    # Pass 1: coarse, undeformed field over a wide central region.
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

    # Warp B by the coarse field using one spline prefilter.
    Yall, Xall = np.mgrid[:a.shape[0], :a.shape[1]].astype(float)
    Xclip = np.clip(Xall, 63.5 - 20.0 * 1.55, 63.5 + 20.0 * 1.55)
    Yclip = np.clip(Yall, 63.5 - 20.0 * 1.55, 63.5 + 20.0 * 1.55)
    u0 = np.clip(_eval_field(c0u, Xclip, Yclip), -9.2, 9.2)
    v0 = np.clip(_eval_field(c0v, Xclip, Yclip), -9.2, 9.2)

    bspl = nd.spline_filter(b, order=3, mode='nearest')
    b1 = nd.map_coordinates(bspl, [Yall + v0, Xall + u0], order=3,
                            mode='nearest', prefilter=False)

    # Pass 2: residual field on a denser central grid after deformation.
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
    Um, Vm, Qm = _run_grid(a, b1, fine_centers, W=Wm, R=5, Nfft=Nm, limit=4.6)

    nqm = int(np.count_nonzero(Qm > 1e-5))
    use_qm = nqm >= 16
    cmu, cmv, _ = _fit_field(Xf, Yf, Um, Vm, Qm, quad=use_qm, h=21.0)

    # Warp again by coarse + residual field.
    Xc2 = np.clip(Xall, 63.5 - 20.0 * 1.35, 63.5 + 20.0 * 1.35)
    Yc2 = np.clip(Yall, 63.5 - 20.0 * 1.35, 63.5 + 20.0 * 1.35)
    u1 = _eval_field(c0u, Xc2, Yc2) + _eval_field(cmu, Xc2, Yc2)
    v1 = _eval_field(c0v, Xc2, Yc2) + _eval_field(cmv, Xc2, Yc2)
    u1 = np.clip(u1, -9.2, 9.2)
    v1 = np.clip(v1, -9.2, 9.2)
    b2 = nd.map_coordinates(bspl, [Yall + v1, Xall + u1], order=3,
                            mode='nearest', prefilter=False)

    # Pass 3: fine residual correlation and local total-field fit.
    Uf, Vf, Qf = _run_grid(a, b2, fine_centers, W=Wf, R=4, Nfft=64, limit=3.6)

    bu = _eval_field(c0u, Xf, Yf) + _eval_field(cmu, Xf, Yf)
    bv = _eval_field(c0v, Xf, Yf) + _eval_field(cmv, Xf, Yf)
    Ut = bu + Uf
    Vt = bv + Vf

    r2f = (Xf - 63.5) ** 2 + (Yf - 63.5) ** 2
    ngood = int(np.count_nonzero((Qf > 1e-4) & (r2f <= 26.0 ** 2)))
    use_quad = ngood >= 12

    fcu, fcv, _ = _fit_field(Xf, Yf, Ut, Vt, Qf, quad=use_quad, h=hf)
    fu, fv = _center_mean(fcu, fcv)

    # Fallback / blend toward the smoothed two-pass field when fine support is weak.
    au0, av0 = _center_mean(c0u, c0v)
    au1, av1 = _center_mean(cmu, cmv)
    fu0, fv0 = au0 + au1, av0 + av1
    alpha = float(np.clip((ngood - 3.0) / 6.0, 0.0, 1.0))
    if ngood < 9 and np.hypot(fu - fu0, fv - fv0) > 2.5:
        alpha *= 0.5

    ans_u = alpha * fu + (1.0 - alpha) * fu0
    ans_v = alpha * fv + (1.0 - alpha) * fv0
    return float(np.clip(ans_u, -9.2, 9.2)), float(np.clip(ans_v, -9.2, 9.2))
