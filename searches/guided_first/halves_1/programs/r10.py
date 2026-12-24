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
    thr = bg + max(2.9 * mad, 0.42 * hmax)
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


def _phi(X, Y):
    xx = (np.asarray(X, float) - 63.5) / 20.0
    yy = (np.asarray(Y, float) - 63.5) / 20.0
    return np.stack([np.ones_like(xx), xx, yy,
                     xx * xx, xx * yy, yy * yy], axis=-1)


def _pad6(c):
    c = np.asarray(c, float)
    out = np.zeros(6)
    out[:min(6, c.size)] = c[:6]
    return out


def _eval6(c, X, Y):
    xx = (np.asarray(X, float) - 63.5) / 20.0
    yy = (np.asarray(Y, float) - 63.5) / 20.0
    return (c[0] + c[1] * xx + c[2] * yy +
            c[3] * xx * xx + c[4] * xx * yy + c[5] * yy * yy)


def _fit_field(X, Y, U, V, Q, quad, h):
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    Q = np.maximum(np.asarray(Q, float), 0.0)
    phi = _phi(X, Y)
    if not quad:
        phi = phi[:, :3]
    kpar = phi.shape[1]

    r2 = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    base = np.exp(-r2 / (2.0 * h * h)) * Q
    if float(base.sum()) <= 1e-12:
        return np.zeros(kpar), np.zeros(kpar)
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
            reg[3:] = 1.1e-2 * avg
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
    return cu, cv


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


def _lk_residual(a, b_spline, ctu_u, ctu_v, h):
    r0, r1 = 32, 96
    ar = a[r0:r1, r0:r1]
    Yr, Xr = np.mgrid[r0:r1, r0:r1].astype(float)
    ary, arx = np.gradient(ar)

    cu0 = _eval6(ctu_u, Xr, Yr)
    cv0 = _eval6(ctu_v, Xr, Yr)

    r2 = (Xr - 63.5) ** 2 + (Yr - 63.5) ** 2
    rad = min(30.0, 1.55 * h)
    mask = r2 <= rad * rad
    w0 = np.exp(-r2 / (2.0 * h * h)) * mask
    w0f = w0.ravel()
    maskf = mask.ravel()
    sw0 = float(w0f.sum()) + 1e-12

    phi = _phi(Xr.ravel(), Yr.ravel())
    pu = np.zeros(6)
    pv = np.zeros(6)
    gate = 0.0

    for it in range(5):
        u = np.clip(cu0 + _eval6(pu, Xr, Yr), -9.5, 9.5)
        v = np.clip(cv0 + _eval6(pv, Xr, Yr), -9.5, 9.5)
        bw = nd.map_coordinates(b_spline, [Yr + v, Xr + u],
                                order=3, mode='nearest', prefilter=False)

        if it == 0:
            af = ar.ravel()
            bf = bw.ravel()
            ma = float((w0f * af).sum() / sw0)
            mb = float((w0f * bf).sum() / sw0)
            aa = af - ma
            bb = bf - mb
            num = float((w0f * aa * bb).sum())
            den = np.sqrt(float((w0f * aa * aa).sum()) *
                          float((w0f * bb * bb).sum())) + 1e-12
            corr0 = num / den
            gate = float(np.clip((corr0 - 0.10) / 0.25, 0.0, 1.0))
            if gate <= 0.0:
                break

        rr = bw - ar
        by, bx = np.gradient(bw)
        gx = 0.5 * (arx + bx)
        gy = 0.5 * (ary + by)

        rrf = rr.ravel()
        vals = rrf[maskf]
        if vals.size < 16:
            break
        med = float(np.median(vals))
        sc = 1.4826 * float(np.median(np.abs(vals - med))) + 1e-9
        delta = max(1.25, 2.6 * sc)
        if it == 0:
            delta *= 1.55
        elif it >= 3:
            delta *= 0.85

        ww = w0f / (1.0 + (rrf / delta) ** 2)
        gxf = gx.ravel()
        gyf = gy.ravel()

        Ju = gxf[:, None] * phi
        Jv = gyf[:, None] * phi
        J = np.concatenate([Ju, Jv], axis=1)
        H = J.T @ (J * ww[:, None])
        rhs = J.T @ (ww * rrf)

        avg = float(np.trace(H)) / 12.0 + 1e-12
        if avg < 1e-7:
            break
        base_reg = np.array([2e-5, 5e-4, 5e-4, 8e-3, 8e-3, 8e-3])
        reg = np.concatenate([base_reg, base_reg]) * avg
        Hr = H + np.diag(reg + 1e-9 * avg)

        try:
            dp = -np.linalg.solve(Hr, rhs)
        except Exception:
            dp = -np.linalg.lstsq(Hr, rhs, rcond=None)[0]

        for k in (0, 6):
            dp[k] = np.clip(dp[k], -0.7, 0.7)
            dp[k + 1:k + 3] = np.clip(dp[k + 1:k + 3], -0.5, 0.5)
            dp[k + 3:k + 6] = np.clip(dp[k + 3:k + 6], -0.35, 0.35)

        pu += dp[:6]
        pv += dp[6:]
        pu[0] = np.clip(pu[0], -1.3, 1.3)
        pv[0] = np.clip(pv[0], -1.3, 1.3)
        pu[1:3] = np.clip(pu[1:3], -1.5, 1.5)
        pv[1:3] = np.clip(pv[1:3], -1.5, 1.5)
        pu[3:] = np.clip(pu[3:], -1.0, 1.0)
        pv[3:] = np.clip(pv[3:], -1.0, 1.0)

        if abs(dp[0]) + abs(dp[6]) < 0.002 and it >= 2:
            break

    return pu, pv, gate


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)
    npart = _count_particles(a)

    ax = [38, 51, 64, 77, 90]
    coarse_centers = [(x, y) for y in ax for x in ax]
    Uc, Vc, Qc = _run_grid(a, b, coarse_centers, W=35, R=9,
                           Nfft=96, limit=8.8)
    Xc = np.array([p[0] for p in coarse_centers], float)
    Yc = np.array([p[1] for p in coarse_centers], float)

    nqc = int(np.count_nonzero(Qc > 1e-5))
    if nqc >= 9:
        c0u, c0v = _fit_field(Xc, Yc, Uc, Vc, Qc, quad=True, h=34.0)
    elif nqc >= 4:
        c0u, c0v = _fit_field(Xc, Yc, Uc, Vc, Qc, quad=False, h=34.0)
    else:
        gu, gv = _global_corr(a, b)
        c0u = np.array([gu, 0.0, 0.0])
        c0v = np.array([gv, 0.0, 0.0])
    c0u = _pad6(c0u)
    c0v = _pad6(c0v)

    Yall, Xall = np.mgrid[:a.shape[0], :a.shape[1]].astype(float)
    Xcl = np.clip(Xall, 63.5 - 31.0, 63.5 + 31.0)
    Ycl = np.clip(Yall, 63.5 - 31.0, 63.5 + 31.0)
    u0 = np.clip(_eval6(c0u, Xcl, Ycl), -9.2, 9.2)
    v0 = np.clip(_eval6(c0v, Xcl, Ycl), -9.2, 9.2)

    bspl = nd.spline_filter(b, order=3, mode='nearest')
    b1 = nd.map_coordinates(bspl, [Yall + v0, Xall + u0],
                            order=3, mode='nearest', prefilter=False)

    if npart >= 40:
        Wm = 21
    elif npart >= 14:
        Wm = 25
    else:
        Wm = 31

    fm_ax = [46, 52, 58, 64, 70, 76, 82]
    fine_centers = [(x, y) for y in fm_ax for x in fm_ax]
    Xf = np.array([p[0] for p in fine_centers], float)
    Yf = np.array([p[1] for p in fine_centers], float)

    Um, Vm, Qm = _run_grid(a, b1, fine_centers, W=Wm, R=5,
                           Nfft=64, limit=4.6)
    nqm = int(np.count_nonzero(Qm > 1e-5))
    cmu, cmv = _fit_field(Xf, Yf, Um, Vm, Qm,
                          quad=(nqm >= 14), h=21.0)
    cmu = _pad6(cmu)
    cmv = _pad6(cmv)
    ctu = c0u + cmu
    ctv = c0v + cmv

    if npart >= 40:
        hlk = 17.0
    elif npart >= 14:
        hlk = 20.0
    else:
        hlk = 24.0

    pu, pv, gate = _lk_residual(a, bspl, ctu, ctv, hlk)
    cu, cv = _center_mean(ctu, ctv)
    du, dv = _center_mean(pu, pv)

    ans_u = cu + gate * du
    ans_v = cv + gate * dv
    return float(np.clip(ans_u, -9.2, 9.2)), \
           float(np.clip(ans_v, -9.2, 9.2))
