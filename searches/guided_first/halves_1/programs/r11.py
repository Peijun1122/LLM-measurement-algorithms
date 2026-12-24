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
    return cu, cv, float(np.sum(base))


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


def _icgn_grid(a, bspl, pred_u, pred_v, centers, W):
    K = len(centers)
    h = W // 2
    w0 = _make_weight(W)
    sw = float(w0.sum()) + 1e-12

    DU = np.zeros(K, float)
    DV = np.zeros(K, float)
    QS = np.zeros(K, float)

    for k, (cx, cy) in enumerate(centers):
        cx = int(round(cx))
        cy = int(round(cy))
        x0, y0 = cx - h, cy - h
        if x0 < 0 or y0 < 0 or x0 + W > a.shape[1] or y0 + W > a.shape[0]:
            continue

        Y, X = np.mgrid[y0:y0 + W, x0:x0 + W].astype(float)
        ap = a[y0:y0 + W, x0:x0 + W]
        pu = _eval6(pred_u, X, Y)
        pv = _eval6(pred_v, X, Y)

        du = dv = 0.0
        corr = 0.0
        tex = 0.0
        last_bw = None

        for it in range(3):
            bw = nd.map_coordinates(bspl, [Y + pv + dv, X + pu + du],
                                    order=3, mode='nearest', prefilter=False)
            last_bw = bw
            am = float((w0 * ap).sum()) / sw
            bm = float((w0 * bw).sum()) / sw
            Ac = ap - am
            Bc = bw - bm

            num = float((w0 * Ac * Bc).sum())
            den_b = float((w0 * Bc * Bc).sum())
            den_a = float((w0 * Ac * Ac).sum())
            if den_a <= 1e-9 or den_b <= 1e-9:
                break

            corr = num / (np.sqrt(den_a * den_b) + 1e-12)
            tex = np.sqrt(den_a / sw)
            if num > 0.0:
                gain = float(np.clip(num / (den_b + 1e-12), 0.30, 3.0))
            else:
                gain = 1.0

            r = gain * Bc - Ac
            gy, gx = np.gradient(bw)
            jx = gain * gx
            jy = gain * gy

            med = float(np.median(r))
            sc = 1.4826 * float(np.median(np.abs(r - med))) + 1e-9
            delta = max(0.85, 2.6 * sc)
            if it == 0:
                delta *= 1.25
            ww = w0 / (1.0 + (r / delta) ** 2)

            hxx = float((ww * jx * jx).sum())
            hxy = float((ww * jx * jy).sum())
            hyy = float((ww * jy * jy).sum())
            rx = float((ww * jx * r).sum())
            ry = float((ww * jy * r).sum())

            tr = hxx + hyy
            if tr <= 1e-9:
                break
            hxx += 2e-5 * tr + 1e-12
            hyy += 2e-5 * tr + 1e-12
            det = hxx * hyy - hxy * hxy
            if det <= 1e-14 * tr * tr:
                break
            dpu = -(hyy * rx - hxy * ry) / det
            dpv = -(-hxy * rx + hxx * ry) / det
            dpu = float(np.clip(dpu, -0.8, 0.8))
            dpv = float(np.clip(dpv, -0.8, 0.8))
            du = float(np.clip(du + dpu, -3.2, 3.2))
            dv = float(np.clip(dv + dpv, -3.2, 3.2))
            if abs(dpu) + abs(dpv) < 0.002 and it >= 1:
                break

        if last_bw is None:
            continue
        qtex = float(np.clip(tex / 0.50, 0.0, 1.0))
        qc = float(np.clip(max(corr, 0.0), 0.0, 1.0))
        q = (qc * qc) * qtex
        if corr <= 0.05:
            q *= 0.2
        DU[k] = du
        DV[k] = dv
        QS[k] = q

    return DU, DV, QS


def _center_mean_corr(cu, cv, pred_u, pred_v, sig2, quad):
    cu = _pad6(cu)
    cv = _pad6(cv)
    pu = _pad6(pred_u)
    pv = _pad6(pred_v)
    mx2 = 8.25 / 400.0
    u = float(cu[0] + (cu[3] + cu[5]) * mx2)
    v = float(cv[0] + (cv[3] + cv[5]) * mx2)
    if quad:
        cru = (cu[3] + cu[5]) - (pu[3] + pu[5])
        crv = (cv[3] + cv[5]) - (pv[3] + pv[5])
        corr_u = float(np.clip(cru * sig2 / 400.0, -0.25, 0.25))
        corr_v = float(np.clip(crv * sig2 / 400.0, -0.25, 0.25))
        u -= corr_u
        v -= corr_v
    return u, v


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)
    npart = _count_particles(a)

    # Pass 1: coarse undeformed local correlation field.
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

    # Deform B by the coarse field once.
    Yall, Xall = np.mgrid[:a.shape[0], :a.shape[1]].astype(float)
    Xclip = np.clip(Xall, 63.5 - 20.0 * 1.55, 63.5 + 20.0 * 1.55)
    Yclip = np.clip(Yall, 63.5 - 20.0 * 1.55, 63.5 + 20.0 * 1.55)
    u0 = np.clip(_eval6(c0u, Xclip, Yclip), -9.2, 9.2)
    v0 = np.clip(_eval6(c0v, Xclip, Yclip), -9.2, 9.2)

    bspl = nd.spline_filter(b, order=3, mode='nearest')
    b1 = nd.map_coordinates(bspl, [Yall + v0, Xall + u0],
                            order=3, mode='nearest', prefilter=False)

    # Pass 2: medium residual correlation after coarse deformation.
    if npart >= 36:
        Wm = 21
    elif npart >= 14:
        Wm = 25
    else:
        Wm = 31

    fm_ax = [46, 52, 58, 64, 70, 76, 82]
    med_centers = [(x, y) for y in fm_ax for x in fm_ax]
    Xm = np.array([p[0] for p in med_centers], float)
    Ym = np.array([p[1] for p in med_centers], float)

    Nm = 64 if Wm <= 25 else 96
    Um, Vm, Qm = _run_grid(a, b1, med_centers, W=Wm, R=5,
                           Nfft=Nm, limit=4.6)
    nqm = int(np.count_nonzero(Qm > 1e-5))
    cmu, cmv, _ = _fit_field(Xm, Ym, Um, Vm, Qm,
                             quad=(nqm >= 14), h=21.0)
    cmu = _pad6(cmu)
    cmv = _pad6(cmv)
    pred_u = c0u + cmu
    pred_v = c0v + cmv

    # Pass 3: local inverse-compositional Gauss-Newton residual refinement.
    if npart >= 36:
        Wf, hf = 19, 15.5
    elif npart >= 14:
        Wf, hf = 23, 19.0
    else:
        Wf, hf = 29, 24.0

    fine_ax = [48, 56, 64, 72, 80]
    fine_centers = [(x, y) for y in fine_ax for x in fine_ax]
    Xf = np.array([p[0] for p in fine_centers], float)
    Yf = np.array([p[1] for p in fine_centers], float)

    DU, DV, QF = _icgn_grid(a, bspl, pred_u, pred_v, fine_centers, Wf)
    Uf = _eval6(pred_u, Xf, Yf) + DU
    Vf = _eval6(pred_v, Xf, Yf) + DV

    r2f = (Xf - 63.5) ** 2 + (Yf - 63.5) ** 2
    ngood = int(np.count_nonzero((QF > 0.012) & (r2f <= 26.0 ** 2)))
    use_quad = ngood >= 9

    fcu, fcv, _ = _fit_field(Xf, Yf, Uf, Vf, QF, quad=use_quad, h=hf)
    fcu = _pad6(fcu)
    fcv = _pad6(fcv)

    sig_w = Wf / 3.6
    fu, fv = _center_mean_corr(fcu, fcv, pred_u, pred_v,
                               sig_w * sig_w, use_quad)

    # Smooth predictor value at the centre is the fallback.
    bu, bv = _center_mean_corr(pred_u, pred_v, pred_u, pred_v, 0.0, True)
    alpha = float(np.clip((ngood - 2.0) / 7.0, 0.0, 1.0))
    if ngood < 8 and np.hypot(fu - bu, fv - bv) > 2.2:
        alpha *= 0.45

    ans_u = alpha * fu + (1.0 - alpha) * bu
    ans_v = alpha * fv + (1.0 - alpha) * bv
    return float(np.clip(ans_u, -9.2, 9.2)), \
           float(np.clip(ans_v, -9.2, 9.2))
