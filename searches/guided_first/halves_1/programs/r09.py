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


def _pad6(c):
    c = np.asarray(c, float)
    if c.size >= 6:
        return c[:6].copy()
    out = np.zeros(6)
    out[:c.size] = c
    return out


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
    return cu, cv, float(np.sum(base))


def _eval_field(coeff, X, Y):
    return _phi(X, Y, True) @ _pad6(coeff)


def _center_mean(cu, cv):
    cu = _pad6(cu)
    cv = _pad6(cv)
    mx2 = 8.25 / 400.0
    return float(cu[0] + (cu[3] + cu[5]) * mx2), \
           float(cv[0] + (cv[3] + cv[5]) * mx2)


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


def _detect(a):
    sm = nd.gaussian_filter(a, 0.65, mode='nearest')
    mx = nd.maximum_filter(sm, size=3, mode='nearest')
    ys, xs = np.nonzero((sm == mx) & (sm > 2.8))
    if len(xs) == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    n = sm.shape[0]
    px = np.empty(len(xs), float)
    py = np.empty(len(xs), float)
    amp = np.empty(len(xs), float)
    logv = np.log(np.maximum(sm, 0.08))
    for k in range(len(xs)):
        x, y = int(xs[k]), int(ys[k])
        dx = dy = 0.0
        if 0 < x < n - 1:
            l, c, r = logv[y, x - 1], logv[y, x], logv[y, x + 1]
            d = l - 2.0 * c + r
            if d < -1e-7:
                dx = 0.5 * (l - r) / d
        if 0 < y < n - 1:
            u, c, d0 = logv[y - 1, x], logv[y, x], logv[y + 1, x]
            d = u - 2.0 * c + d0
            if d < -1e-7:
                dy = 0.5 * (u - d0) / d
        px[k] = x + np.clip(dx, -0.5, 0.5)
        py[k] = y + np.clip(dy, -0.5, 0.5)
        amp[k] = sm[y, x]
    return px, py, amp


def _fit_residual(X, Y, RX, RY, W, h):
    phi = _phi(X, Y, True)
    r2 = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    base = np.exp(-r2 / (2.0 * h * h)) * np.asarray(W, float) + 1e-10
    w = base.copy()
    cu = np.zeros(6)
    cv = np.zeros(6)
    for it in range(3):
        H = phi.T @ (phi * w[:, None])
        bu = phi.T @ (w * RX)
        bv = phi.T @ (w * RY)
        avg = float(np.trace(H)) / 6.0 + 1e-12
        reg = np.array([0.0, 8e-4, 8e-4, 5e-3, 5e-3, 5e-3]) * avg
        Hr = H + np.diag(reg + 1e-9 * avg)
        try:
            cu = np.linalg.solve(Hr, bu)
            cv = np.linalg.solve(Hr, bv)
        except Exception:
            cu = np.linalg.lstsq(Hr, bu, rcond=None)[0]
            cv = np.linalg.lstsq(Hr, bv, rcond=None)[0]
        if it == 2:
            break
        pu = phi @ cu
        pv = phi @ cv
        rho = np.sqrt((RX - pu) ** 2 + (RY - pv) ** 2)
        sc = 1.4826 * float(np.median(rho)) + 1e-12
        delta = max(0.50, 2.6 * sc)
        w = base / (1.0 + (rho / delta) ** 2)
    return cu, cv


def _icp_refine(a, b, base_u, base_v):
    Ax, Ay, Aa = _detect(a)
    Bx, By, Ba = _detect(b)
    if len(Ax) < 4 or len(Bx) < 4:
        return None, 0
    ra2 = (Ax - 63.5) ** 2 + (Ay - 63.5) ** 2
    ma = ra2 <= 38.0 ** 2
    rb2 = (Bx - 63.5) ** 2 + (By - 63.5) ** 2
    mb = rb2 <= 50.0 ** 2
    Ax, Ay, Aa = Ax[ma], Ay[ma], Aa[ma]
    Bx, By, Ba = Bx[mb], By[mb], Ba[mb]
    if len(Ax) < 4 or len(Bx) < 4:
        return None, 0
    if len(Ax) > 420:
        idx = np.argsort((Ax - 63.5) ** 2 + (Ay - 63.5) ** 2)[:420]
        Ax, Ay, Aa = Ax[idx], Ay[idx], Aa[idx]

    cu = _pad6(base_u).copy()
    cv = _pad6(base_v).copy()
    radii = (2.0, 1.35, 1.0)
    ng_last = 0
    for it in range(3):
        pu = _eval_field(cu, Ax, Ay)
        pv = _eval_field(cv, Ax, Ay)
        qx = Ax + pu
        qy = Ay + pv
        D = (qx[:, None] - Bx[None, :]) ** 2 + \
            (qy[:, None] - By[None, :]) ** 2
        jb = np.argmin(D, axis=1)
        dmin = D[np.arange(len(vector := Ax)), jb] if False else D[np.arange(len(Ax)), jb]
        src = np.argmin(D, axis=0)
        mutual = (src[jb] == np.arange(len(Ax))) & (dmin <= radii[it] ** 2)
        if np.count_nonzero(mutual) < 4:
            ng_last = 0
            continue
        ia = np.nonzero(mutual)[0]
        jj = jb[ia]
        dx = Bx[jj] - Ax[ia]
        dy = By[jj] - Ay[ia]
        rx = dx - pu[ia]
        ry = dy - pv[ia]
        r2 = ((Ax[ia] - 63.5) ** 2 + (Ay[ia] - 63.5) ** 2)
        ng_last = int(np.count_nonzero((r2 <= 30.0 ** 2) &
                                       ((rx * rx + ry * ry) <= 0.9 ** 2)))
        W = np.clip(np.minimum(Aa[ia], Ba[jj]), 0.5, 6.0)
        du, dv = _fit_residual(Ax[ia], Ay[ia], rx, ry, W, 20.0)
        du = np.clip(du, -2.0, 2.0)
        dv = np.clip(dv, -2.0, 2.0)
        du[1:] = np.clip(du[1:], -3.0, 3.0)
        dv[1:] = np.clip(dv[1:], -3.0, 3.0)
        cu += du
        cv += dv
    return (cu, cv), ng_last


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)
    npart = _count_particles(a)

    ax = [38, 51, 64, 77, 90]
    coarse_centers = [(x, y) for y in ax for x in ax]
    Uc, Vc, Qc = _run_grid(a, b, coarse_centers, W=35, R=9, Nfft=96, limit=8.8)
    Xc = np.array([p[0] for p in coarse_centers], float)
    Yc = np.array([p[1] for p in coarse_centers], float)

    nqc = int(np.count_nonzero(Qc > 1e-5))
    if nqc >= 8:
        c0u, c0v, _ = _fit_field(Xc, Yc, Uc, Vc, Qc, quad=True, h=34.0)
    elif nqc >= 4:
        c0u, c0v, _ = _fit_field(Xc, Yc, Uc, Vc, Qc, quad=False, h=34.0)
    else:
        gu, gv = _global_corr(a, b)
        c0u = np.array([gu, 0.0, 0.0])
        c0v = np.array([gv, 0.0, 0.0])
    c0u = _pad6(c0u)
    c0v = _pad6(c0v)

    Yall, Xall = np.mgrid[:a.shape[0], :a.shape[1]].astype(float)
    Xclip = np.clip(Xall, 63.5 - 20.0 * 1.55, 63.5 + 20.0 * 1.55)
    Yclip = np.clip(Yall, 63.5 - 20.0 * 1.55, 63.5 + 20.0 * 1.55)
    u0 = np.clip(_eval_field(c0u, Xclip, Yclip), -9.2, 9.2)
    v0 = np.clip(_eval_field(c0v, Xclip, Yclip), -9.2, 9.2)
    bspl = nd.spline_filter(b, order=3, mode='nearest')
    b1 = nd.map_coordinates(bspl, [Yall + v0, Xall + u0], order=3,
                            mode='nearest', prefilter=False)

    if npart >= 40:
        Wm, Wf, hf = 21, 17, 15.0
    elif npart >= 14:
        Wm, Wf, hf = 25, 21, 19.0
    else:
        Wm, Wf, hf = 31, 27, 24.0

    fm_ax = [48, 56, 64, 72, 80]
    fine_centers = [(x, y) for y in fm_ax for x in fm_ax]
    Xf = np.array([p[0] for p in fine_centers], float)
    Yf = np.array([p[1] for p in fine_centers], float)

    Nm = 64
    Um, Vm, Qm = _run_grid(a, b1, fine_centers, W=Wm, R=5, Nfft=Nm, limit=4.6)
    nqm = int(np.count_nonzero(Qm > 1e-5))
    use_qm = nqm >= 14
    cmu, cmv, _ = _fit_field(Xf, Yf, Um, Vm, Qm, quad=use_qm, h=21.0)
    cmu = _pad6(cmu)
    cmv = _pad6(cmv)
    ctu = c0u + cmu
    ctv = c0v + cmv

    Xc2 = np.clip(Xall, 63.5 - 20.0 * 1.35, 63.5 + 20.0 * 1.35)
    Yc2 = np.clip(Yall, 63.5 - 20.0 * 1.35, 63.5 + 20.0 * 1.35)
    u1 = np.clip(_eval_field(ctu, Xc2, Yc2), -9.2, 9.2)
    v1 = np.clip(_eval_field(ctv, Xc2, Yc2), -9.2, 9.2)
    b2 = nd.map_coordinates(bspl, [Yall + v1, Xall + u1], order=3,
                            mode='nearest', prefilter=False)

    Uf, Vf, Qf = _run_grid(a, b2, fine_centers, W=Wf, R=4, Nfft=64, limit=3.6)
    bu = _eval_field(ctu, Xf, Yf)
    bv = _eval_field(ctv, Xf, Yf)
    Ut = bu + Uf
    Vt = bv + Vf
    r2f = (Xf - 63.5) ** 2 + (Yf - 63.5) ** 2
    ngood = int(np.count_nonzero((Qf > 1e-4) & (r2f <= 26.0 ** 2)))
    use_quad = ngood >= 10
    fcu, fcv, _ = _fit_field(Xf, Yf, Ut, Vt, Qf, quad=use_quad, h=hf)
    fcu = _pad6(fcu)
    fcv = _pad6(fcv)

    fu0, fv0 = _center_mean(ctu, ctv)
    au0, av0 = _center_mean(c0u, c0v)
    au1, av1 = _center_mean(cmu, cmv)
    fallback_u, fallback_v = au0 + au1, av0 + av1
    corr_u, corr_v = _center_mean(fcu, fcv)
    alpha_c = float(np.clip((ngood - 3.0) / 7.0, 0.0, 1.0))
    if ngood < 9 and np.hypot(corr_u - fallback_u, corr_v - fallback_v) > 2.5:
        alpha_c *= 0.5
    base_u = alpha_c * corr_u + (1.0 - alpha_c) * fallback_u
    base_v = alpha_c * corr_v + (1.0 - alpha_c) * fallback_v

    icp, ng = _icp_refine(a, b, fcu, fcv)
    if icp is not None:
        iu, iv = _center_mean(icp[0], icp[1])
        alpha_i = float(np.clip((ng - 2.0) / 7.0, 0.0, 1.0))
        if ng < 10 and np.hypot(iu - corr_u, iv - corr_v) > 2.0:
            alpha_i *= 0.45
        ans_u = alpha_i * iu + (1.0 - alpha_i) * base_u
        ans_v = alpha_i * iv + (1.0 - alpha_i) * base_v
    else:
        ans_u, ans_v = base_u, base_v

    return float(np.clip(ans_u, -9.2, 9.2)), \
           float(np.clip(ans_v, -9.2, 9.2))
