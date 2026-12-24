import numpy as np
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.55, 0.55))


def _prep(I, G):
    H = np.asarray(I, float) - np.asarray(G, float)
    return (nd.gaussian_filter(H, 0.72, mode='nearest')
            - nd.gaussian_filter(H, 3.0, mode='nearest'))


def _initial(a, b):
    n = a.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(float)
    c = 63.5
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 30.0 ** 2))
    sw = float(w.sum()) + 1e-30
    aa = (a - float((w * a).sum()) / sw) * w
    bb = (b - float((w * b).sum()) / sw) * w
    if float((aa * aa).sum() + (bb * bb).sum()) <= 1e-16:
        return 0.0, 0.0
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    R = 10
    q = n // 2
    S = C[q - R:q + R + 1, q - R:q + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    dx = _p3(float(S[j, i - 1]), float(S[j, i]), float(S[j, i + 1])) if 0 < i < 2 * R else 0.0
    dy = _p3(float(S[j - 1, i]), float(S[j, i]), float(S[j + 1, i])) if 0 < j < 2 * R else 0.0
    return (float(np.clip(i - R + dx, -10.0, 10.0)),
            float(np.clip(j - R + dy, -10.0, 10.0)))


def _fit_res(x, y, us, vs, base, W, robust=1.0):
    outu = np.zeros(6)
    outv = np.zeros(6)
    if len(x) == 0:
        return outu, outv
    good = base > 1e-12
    if np.count_nonzero(good) < 1:
        return outu, outv
    x, y, us, vs, base = x[good], y[good], us[good], vs[good], base[good]
    n = len(x)
    delta = (W * W - 1.0) / 1200.0
    D = np.column_stack([np.ones(n), x, y, x * x + delta, x * y, y * y + delta])
    if n >= 8:
        idx = [0, 1, 2, 3, 4, 5]
    elif n >= 2:
        idx = [0, 1, 2]
    else:
        idx = [0]
    Ds = D[:, idx]
    k = Ds.shape[1]
    w0 = base / (float(np.max(base)) + 1e-30)
    w = w0.copy()
    coef_u = np.zeros(k)
    coef_v = np.zeros(k)
    for it in range(3):
        H = Ds.T @ (Ds * w[:, None])
        tr = max(float(np.trace(H)), 1e-12)
        H += np.eye(k) * (1e-5 * tr / k + 1e-12)
        rhs = Ds.T @ (w[:, None] * np.column_stack([us, vs]))
        try:
            cf = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            cf = np.linalg.lstsq(H, rhs, rcond=None)[0]
        coef_u, coef_v = cf[:, 0], cf[:, 1]
        if it < 2 and n > k:
            res = np.hypot(us - Ds @ coef_u, vs - Ds @ coef_v)
            delta_r = robust * max(0.72, 2.7 * float(np.median(res)))
            w = w0 * np.minimum(1.0, delta_r / (res + 1e-9))
    for j, ci in enumerate(idx):
        outu[ci] = coef_u[j]
        outv[ci] = coef_v[j]
    return outu, outv


def _measure(Aw, Bw, W, R, sig2, sigma_px, offsets,
             multi=False, peak_frac=0.68, peak_pow=1.5):
    I = Aw.shape[0]
    h = W // 2
    L = W + 2 * R
    S = 2 * R + 1
    N2 = float(W * W)
    reg = 0.12 * N2 * sig2 + 1e-9

    ma = nd.uniform_filter(Aw, W, mode='nearest')
    va = np.maximum(nd.uniform_filter(Aw * Aw, W, mode='nearest') - ma * ma, 0.0) * N2
    mb = nd.uniform_filter(Bw, W, mode='nearest')
    vb = np.maximum(nd.uniform_filter(Bw * Bw, W, mode='nearest') - mb * mb, 0.0) * N2

    xs, ys, us, vs, ws = [], [], [], [], []
    c0 = 64.0

    for oy in offsets:
        for ox in offsets:
            cy = int(round(c0 + oy))
            cx = int(round(c0 + ox))
            sy = cy - h - R
            sx = cx - h - R
            if sy < 0 or sx < 0 or sy + L > I or sx + L > I:
                continue

            TA = Aw[cy - h:cy + h + 1, cx - h:cx + h + 1]
            TB = Bw[cy - h:cy + h + 1, cx - h:cx + h + 1]
            if TA.shape != (W, W) or TB.shape != (W, W):
                continue
            tA = TA - TA.mean()
            tB = TB - TB.mean()
            saA = float(np.sum(tA * tA))
            saB = float(np.sum(tB * tB))
            if saA <= 1e-12 or saB <= 1e-12:
                continue

            QA = Aw[sy:sy + L, sx:sx + L]
            QB = Bw[sy:sy + L, sx:sx + L]
            numF = np.tensordot(sliding_window_view(QB, (W, W)), tA,
                                axes=([2, 3], [0, 1]))
            numR = np.tensordot(sliding_window_view(QA, (W, W)), tB,
                                axes=([2, 3], [0, 1]))
            vBs = vb[cy - R:cy + R + 1, cx - R:cx + R + 1]
            vAs = va[cy - R:cy + R + 1, cx - R:cx + R + 1]
            CF = numF / (np.sqrt((saA + reg) * (vBs + reg)) + 1e-12)
            CR = numR / (np.sqrt((saB + reg) * (vAs + reg)) + 1e-12)
            C = CF + CR[::-1, ::-1]

            floor = float(np.median(C))
            cmax = float(np.max(C))
            maxprom = cmax - floor
            if not np.isfinite(cmax) or maxprom < 0.15:
                continue

            s4A = float(np.sum((tA * tA) ** 2))
            s4B = float(np.sum((tB * tB) ** 2))
            neA = saA * saA / (s4A + 1e-20)
            neB = saB * saB / (s4B + 1e-20)
            nf = float(np.clip(min(neA, neB) / 18.0, 0.12, 2.5))

            rr2 = (cx - 63.5) ** 2 + (cy - 63.5) ** 2
            spatial = float(np.exp(-rr2 / (2.0 * sigma_px * sigma_px)))
            xn = (cx - 63.5) / 10.0
            yn = (cy - 63.5) / 10.0

            if not multi:
                j, i = np.unravel_index(np.argmax(C), C.shape)
                pk = float(C[j, i])
                qv = pk - floor
                if qv < 0.15:
                    continue
                edge = (j == 0 or j == S - 1 or i == 0 or i == S - 1)
                if edge:
                    dx = dy = 0.0
                else:
                    dx = _p3(float(C[j, i - 1]), pk, float(C[j, i + 1]))
                    dy = _p3(float(C[j - 1, i]), pk, float(C[j + 1, i]))
                u = float(i - R + dx)
                v = float(j - R + dy)
                wt = qv * qv * nf * spatial
                if edge:
                    wt *= 0.25
                if not np.isfinite(wt) or wt <= 0.0:
                    continue
                xs.append(xn)
                ys.append(yn)
                us.append(u)
                vs.append(v)
                ws.append(wt)
            else:
                lm = (C == nd.maximum_filter(C, size=3, mode='constant', cval=-1e9))
                idx = np.argwhere(lm)
                if len(idx) == 0:
                    continue
                vals = C[idx[:, 0], idx[:, 1]]
                order = np.argsort(vals)[::-1]
                chosen = []
                for oi in order:
                    jj = int(idx[oi, 0])
                    ii = int(idx[oi, 1])
                    if C[jj, ii] - floor < peak_frac * maxprom:
                        break
                    if any(abs(jj - a) <= 1 and abs(ii - b) <= 1 for a, b in chosen):
                        continue
                    chosen.append((jj, ii))

                cands = []
                for j, i in chosen:
                    pk = float(C[j, i])
                    prom = pk - floor
                    if prom <= 0.0:
                        continue
                    edge = (j == 0 or j == S - 1 or i == 0 or i == S - 1)
                    if edge:
                        dx = dy = 0.0
                    else:
                        dx = _p3(float(C[j, i - 1]), pk, float(C[j, i + 1]))
                        dy = _p3(float(C[j - 1, i]), pk, float(C[j + 1, i]))
                    u = float(i - R + dx)
                    v = float(j - R + dy)
                    rel = (prom / maxprom) ** peak_pow
                    if edge:
                        rel *= 0.25
                    if np.isfinite(rel) and rel > 0.0:
                        cands.append((rel, u, v))

                if not cands:
                    continue
                srel = sum(c[0] for c in cands)
                if not np.isfinite(srel) or srel <= 0.0:
                    continue
                patch_base = maxprom * maxprom * nf * spatial
                for rel, u, v in cands:
                    wt = patch_base * rel / srel
                    if not np.isfinite(wt) or wt <= 0.0:
                        continue
                    xs.append(xn)
                    ys.append(yn)
                    us.append(u)
                    vs.append(v)
                    ws.append(wt)

    if not xs:
        return (np.empty(0), np.empty(0), np.empty(0), np.empty(0), np.empty(0))
    return (np.asarray(xs), np.asarray(ys), np.asarray(us),
            np.asarray(vs), np.asarray(ws))


def _norm_deriv(d, a, s, w, sw):
    dm = float((w * d).sum()) / (sw + 1e-30)
    dc = d - dm
    return dc / s - a * (float((w * a * dc).sum()) / (s * s * s + 1e-30))


def _lk_pass(SA, SB, Uin, Vin, sig2, sigma_lk, rob=1.0, quad=True):
    k0, k1 = 24, 104
    Yg, Xg = np.mgrid[:128, :128].astype(float)
    Y = Yg[k0:k1, k0:k1]
    X = Xg[k0:k1, k0:k1]

    rr2 = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    w0 = np.exp(-rr2 / (2.0 * sigma_lk * sigma_lk))

    xq = (X - 63.5) / 12.0
    yq = (Y - 63.5) / 12.0
    one = np.ones_like(X)
    if quad:
        phi_arr = np.stack([one, xq, yq,
                            xq * xq, xq * yq, yq * yq], axis=-1)
    else:
        phi_arr = np.stack([one, xq, yq], axis=-1)
    npar = phi_arr.shape[-1]
    Pflat = phi_arr.reshape(-1, npar)

    Ub = Uin[k0:k1, k0:k1]
    Vb = Vin[k0:k1, k0:k1]
    ru = np.zeros(npar)
    rv = np.zeros(npar)

    for it in range(3):
        Ures = (Pflat @ ru).reshape(Y.shape)
        Vres = (Pflat @ rv).reshape(Y.shape)
        Ut = Ub + Ures
        Vt = Vb + Vres

        yA = Y - 0.5 * Vt
        xA = X - 0.5 * Ut
        yB = Y + 0.5 * Vt
        xB = X + 0.5 * Ut

        Aw = nd.map_coordinates(SA, [yA, xA], order=3, prefilter=False,
                                mode='constant', cval=0.0)
        Bw = nd.map_coordinates(SB, [yB, xB], order=3, prefilter=False,
                                mode='constant', cval=0.0)

        ins = ((yA >= 1.0) & (yA <= 126.0) & (xA >= 1.0) & (xA <= 126.0) &
               (yB >= 1.0) & (yB <= 126.0) & (xB >= 1.0) & (xB <= 126.0))
        w = w0 * ins.astype(float)
        sw = float(w.sum())
        if sw <= 1.0:
            break

        ma = float((w * Aw).sum()) / sw
        mb = float((w * Bw).sum()) / sw
        a = Aw - ma
        b = Bw - mb
        va = float((w * a * a).sum())
        vb = float((w * b * b).sum())
        floor = 0.12 * sw * sig2
        sa = float(np.sqrt(va + floor + 1e-12))
        sb = float(np.sqrt(vb + floor + 1e-12))

        an = a / sa
        bn = b / sb
        e = an - bn

        rms = float(np.sqrt((w * e * e).sum() / sw))
        sc = (5.0 * rms + 0.012) * rob
        robw = 1.0 / (1.0 + (e / sc) ** 2)
        wn = w * robw
        swn = float(wn.sum())

        use_renorm = (np.isfinite(swn) and swn > 0.18 * sw)
        if use_renorm:
            ma2 = float((wn * Aw).sum()) / swn
            mb2 = float((wn * Bw).sum()) / swn
            a2 = Aw - ma2
            b2 = Bw - mb2
            va2 = float((wn * a2 * a2).sum())
            vb2 = float((wn * b2 * b2).sum())
            fl2 = 0.12 * swn * sig2
            sa2 = float(np.sqrt(max(va2, 0.0) + fl2 + 1e-12))
            sb2 = float(np.sqrt(max(vb2, 0.0) + fl2 + 1e-12))
            an2 = a2 / sa2
            bn2 = b2 / sb2
            e2 = an2 - bn2
            rms2 = float(np.sqrt((w * e2 * e2).sum() / sw))
            sc2 = (4.0 * rms2 + 0.010) * rob
            rob2 = 1.0 / (1.0 + (e2 / sc2) ** 2)
            ww = w * rob2
            wnorm, swnorm = wn, swn
            a_n, b_n = a2, b2
            sa_n, sb_n = sa2, sb2
            e = e2
        else:
            ww = wn
            wnorm, swnorm = w, sw
            a_n, b_n = a, b
            sa_n, sb_n = sa, sb

        gyA, gxA = np.gradient(Aw)
        gyB, gxB = np.gradient(Bw)

        cols = []
        for comp in range(2):
            gA = gxA if comp == 0 else gyA
            gB = gxB if comp == 0 else gyB
            sgn = -0.5
            for j in range(npar):
                ph = phi_arr[:, :, j]
                dA = sgn * ph * gA
                dB = (-sgn) * ph * gB
                dan = _norm_deriv(dA, a_n, sa_n, wnorm, swnorm)
                dbn = _norm_deriv(dB, b_n, sb_n, wnorm, swnorm)
                cols.append((dan - dbn).ravel())

        J = np.stack(cols, axis=1)
        wv = ww.ravel()
        Jw = J * np.sqrt(wv)[:, None]
        H = Jw.T @ Jw
        rhs = J.T @ (wv * e.ravel())
        tr = float(np.trace(H))
        if not np.isfinite(tr) or tr <= 1e-18:
            break
        H += np.eye(2 * npar) * (1.0e-2 * tr / (2.0 * npar) + 0.01)
        try:
            dp = -np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]
        if not np.all(np.isfinite(dp)):
            break

        stepU = Pflat @ dp[:npar]
        stepV = Pflat @ dp[npar:]
        mx = max(float(np.max(np.abs(stepU))), float(np.max(np.abs(stepV))))
        if mx > 0.8:
            dp *= 0.8 / mx
            stepU *= 0.8 / mx
            stepV *= 0.8 / mx
        ru += dp[:npar]
        rv += dp[npar:]
        if mx < 1.0e-3:
            break

    Ures = (Pflat @ ru).reshape(Y.shape)
    Vres = (Pflat @ rv).reshape(Y.shape)
    Uout = Uin.copy()
    Vout = Vin.copy()
    Uout[k0:k1, k0:k1] += np.clip(Ures, -1.5, 1.5)
    Vout[k0:k1, k0:k1] += np.clip(Vres, -1.5, 1.5)
    return Uout, Vout


def _odd_near(v, lo, hi):
    k = int(np.floor(float(v) + 0.5))
    if k % 2 == 0:
        k += 1
    k = int(np.clip(k, lo, hi))
    if k % 2 == 0:
        k += 1
    return k


def _poly_field(pu, pv, xn, yn):
    U = (pu[0] + pu[1] * xn + pu[2] * yn +
         pu[3] * xn * xn + pu[4] * xn * yn + pu[5] * yn * yn)
    V = (pv[0] + pv[1] * xn + pv[2] * yn +
         pv[3] * xn * xn + pv[4] * xn * yn + pv[5] * yn * yn)
    return np.clip(U, -12.0, 12.0), np.clip(V, -12.0, 12.0)


def _central_strain(U, V):
    r0, r1 = 54, 74
    gyu, gxu = np.gradient(U[r0:r1, r0:r1])
    gyv, gxv = np.gradient(V[r0:r1, r0:r1])
    s = float(np.sqrt(np.mean(gxu * gxu + gyu * gyu +
                              gxv * gxv + gyv * gyv)))
    return s if np.isfinite(s) else 0.0


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    DA = _prep(A, G)
    DB = _prep(B, G)
    vals = np.concatenate([DA.ravel(), DB.ravel()])
    med = float(np.median(vals))
    sig = 1.4826 * float(np.median(np.abs(vals - med)))
    sig = max(sig, 1e-6)
    sig2 = sig * sig

    PA = np.maximum(DA, 0.0)
    PB = np.maximum(DB, 0.0)

    def _count(P):
        mx = nd.maximum_filter(P, size=3, mode='nearest')
        return int(np.sum((P >= mx) & (P > 1.8 * sig)))

    dens = 0.5 * (_count(PA) + _count(PB)) / float(PA.size)
    dens = float(np.clip(dens, 0.004, 0.16))

    SPA = nd.spline_filter(PA, order=3, mode='nearest')
    SPB = nd.spline_filter(PB, order=3, mode='nearest')
    SDA = nd.spline_filter(DA, order=3, mode='nearest')
    SDB = nd.spline_filter(DB, order=3, mode='nearest')

    u0, v0 = _initial(PA, PB)
    if not (np.isfinite(u0) and np.isfinite(v0)):
        u0 = v0 = 0.0
    pu = np.array([u0, 0.0, 0.0, 0.0, 0.0, 0.0])
    pv = np.array([v0, 0.0, 0.0, 0.0, 0.0, 0.0])

    n = 128
    Y, X = np.mgrid[:n, :n].astype(float)
    xn = (X - 63.5) / 10.0
    yn = (Y - 63.5) / 10.0

    base_s = np.sqrt(5.0 / (np.pi * max(dens, 1e-4)))
    Wmid = _odd_near(np.sqrt(6.5 / dens), 11, 19)
    Wfin = _odd_near(np.sqrt(4.0 / dens), 9, 17)

    off_big = (-20, -10, 0, 10, 20)
    off_mid = (-16, -8, 0, 8, 16)

    stages = (
        (25, 8, off_big, 32.0, 1, False),
        (15, 5, off_big, 24.0, 1, False),
        (Wmid, 3, off_mid, 16.0, 3, False),
    )

    for W, R, offs, sigma_px, order, is_multi in stages:
        U, V = _poly_field(pu, pv, xn, yn)
        yA = Y - 0.5 * V
        xA = X - 0.5 * U
        yB = Y + 0.5 * V
        xB = X + 0.5 * U

        if order == 3:
            Aw = nd.map_coordinates(SPA, [yA, xA], order=3, prefilter=False,
                                    mode='constant', cval=0.0)
            Bw = nd.map_coordinates(SPB, [yB, xB], order=3, prefilter=False,
                                    mode='constant', cval=0.0)
        else:
            Aw = nd.map_coordinates(PA, [yA, xA], order=order,
                                    mode='constant', cval=0.0)
            Bw = nd.map_coordinates(PB, [yB, xB], order=order,
                                    mode='constant', cval=0.0)

        x, y, us, vs, wt = _measure(Aw, Bw, W, R, sig2, sigma_px, offs,
                                    multi=is_multi)
        if len(x) >= 2:
            cu, cv = _fit_res(x, y, us, vs, wt, W)
            pu += cu
            pv += cv

    Up, Vp = _poly_field(pu, pv, xn, yn)
    strain_pre = _central_strain(Up, Vp)
    pre_hi = float(np.clip((strain_pre - 0.040) / 0.14, 0.0, 1.0))

    Rfin = 3 if (pre_hi > 0.22 and dens > 0.018) else 2
    t_hi = float(np.clip((pre_hi - 0.15) / 0.65, 0.0, 1.0))
    peak_frac = 0.68 - 0.09 * t_hi
    peak_pow = 1.75 - 0.55 * pre_hi
    sig_fin = float(np.clip(1.05 * base_s, 10.0, 15.5))
    sig_fin = max(8.0, sig_fin * (1.0 - 0.18 * pre_hi))

    # Localize the final measurement where a shear/vortex would make a wide
    # block collapse two branches onto the same block centre.  Require enough
    # particles so that the narrower symmetric blocks remain well conditioned.
    Wfin_eff = Wfin
    if pre_hi > 0.45 and dens > 0.035:
        Wfin_eff = min(Wfin_eff, 13)
    if pre_hi > 0.72 and dens > 0.065:
        Wfin_eff = min(Wfin_eff, 11)

    if Wfin_eff <= 13:
        off_fin = (-9, -6, -3, 0, 3, 6, 9)
    else:
        off_fin = (-8, -4, 0, 4, 8)

    U, V = _poly_field(pu, pv, xn, yn)
    yA = Y - 0.5 * V
    xA = X - 0.5 * U
    yB = Y + 0.5 * V
    xB = X + 0.5 * U
    Aw = nd.map_coordinates(SPA, [yA, xA], order=3, prefilter=False,
                            mode='constant', cval=0.0)
    Bw = nd.map_coordinates(SPB, [yB, xB], order=3, prefilter=False,
                            mode='constant', cval=0.0)

    final_data = None
    final_cu = None
    final_cv = None
    x, y, us, vs, wt = _measure(Aw, Bw, Wfin_eff, Rfin, sig2, sig_fin,
                                off_fin, multi=True, peak_frac=peak_frac,
                                peak_pow=peak_pow)
    if len(x) >= 2:
        cu, cv = _fit_res(x, y, us, vs, wt, Wfin_eff,
                          robust=1.0 + 0.75 * pre_hi)
        pu += cu
        pv += cv
        final_data = (x, y, us, vs, wt)
        final_cu = cu.copy()
        final_cv = cv.copy()

    Ubase, Vbase = _poly_field(pu, pv, xn, yn)

    if final_data is not None:
        fx, fy, fus, fvs, fwt = final_data
        good = fwt > 1e-12
        if np.count_nonzero(good) >= 2:
            fx, fy = fx[good], fy[good]
            fus, fvs = fus[good], fvs[good]
            fwt = fwt[good]
            du = (final_cu[0] + final_cu[1] * fx + final_cu[2] * fy +
                  final_cu[3] * fx * fx + final_cu[4] * fx * fy +
                  final_cu[5] * fy * fy)
            dv = (final_cv[0] + final_cv[1] * fx + final_cv[2] * fy +
                  final_cv[3] * fx * fx + final_cv[4] * fx * fy +
                  final_cv[5] * fy * fy)
            ru = fus - du
            rv = fvs - dv
            rm = np.hypot(ru, rv)
            medr = float(np.median(rm)) if len(rm) else 0.0
            rscale = max(0.45, (2.2 + 0.7 * pre_hi) * medr)
            rw = np.minimum(1.0, rscale / (rm + 1e-9))
            wi = fwt * rw
            swi = float(wi.sum())
            if np.isfinite(swi) and swi > 0.0:
                wi = wi / swi
                k0, k1 = 24, 104
                Xc = xn[k0:k1, k0:k1]
                Yc = yn[k0:k1, k0:k1]
                num_u = np.zeros_like(Xc)
                num_v = np.zeros_like(Xc)
                den = np.full_like(Xc, 0.05)
                sl = max(0.38, 0.50 - 0.10 * pre_hi)
                inv2s = 1.0 / (2.0 * sl * sl)
                for ii in range(len(fx)):
                    if wi[ii] <= 1e-8:
                        continue
                    K = np.exp(-((Xc - fx[ii]) ** 2 +
                                 (Yc - fy[ii]) ** 2) * inv2s)
                    wk = wi[ii] * K
                    num_u += wk * ru[ii]
                    num_v += wk * rv[ii]
                    den += wk
                damp = 0.70 + 0.18 * pre_hi
                gu = np.clip(damp * num_u / den, -0.9, 0.9)
                gv = np.clip(damp * num_v / den, -0.9, 0.9)
                Ubase[k0:k1, k0:k1] = np.clip(Ubase[k0:k1, k0:k1] + gu, -12.0, 12.0)
                Vbase[k0:k1, k0:k1] = np.clip(Vbase[k0:k1, k0:k1] + gv, -12.0, 12.0)

    strain = _central_strain(Ubase, Vbase)
    shear_hi = float(np.clip((strain - 0.035) / 0.13, 0.0, 1.0))

    sig_wide = float(np.clip(1.32 * base_s, 9.0, 15.5))
    sig_mid = float(np.clip(0.95 * base_s, 6.5, 11.5))
    sig_mid = max(5.5, sig_mid * (1.0 - 0.12 * shear_hi))
    sig_tight = float(np.clip(0.68 * base_s, 4.8, 8.5))
    sig_tight = max(4.3, sig_tight * (1.0 - 0.15 * shear_hi))

    rob_mid = 1.0 + 0.65 * shear_hi
    rob_tight = 1.0 + 0.55 * shear_hi

    U1, V1 = _lk_pass(SDA, SDB, Ubase, Vbase, sig2, sig_wide,
                      rob=1.0 + 0.30 * shear_hi, quad=True)
    sl = slice(59, 69)
    u1 = float(np.mean(U1[sl, sl]))
    v1 = float(np.mean(V1[sl, sl]))

    U2, V2 = _lk_pass(SDA, SDB, U1, V1, sig2, sig_mid,
                      rob=rob_mid, quad=True)
    u2 = float(np.mean(U2[sl, sl]))
    v2 = float(np.mean(V2[sl, sl]))

    beta = 0.50 + 0.40 * min(dens / 0.08, 1.0) + 0.08 * shear_hi
    if not (np.isfinite(u2) and np.isfinite(v2) and
            np.isfinite(u1) and np.isfinite(v1)):
        um, vm = u1, v1
    else:
        diff = float(np.hypot(u2 - u1, v2 - v1))
        if diff < 0.25:
            beta = min(0.95, beta + 0.10)
        elif diff > 1.4:
            beta *= 0.15
        elif diff > 0.8:
            beta *= 0.55
        um = u1 + beta * (u2 - u1)
        vm = v1 + beta * (v2 - v1)

    if dens > 0.020 and np.isfinite(um) and np.isfinite(vm):
        U3, V3 = _lk_pass(SDA, SDB, U2, V2, sig2, sig_tight,
                          rob=rob_tight, quad=False)
        u3 = float(np.mean(U3[sl, sl]))
        v3 = float(np.mean(V3[sl, sl]))
        if np.isfinite(u3) and np.isfinite(v3):
            d3 = float(np.hypot(u3 - u2, v3 - v2))
            gam = (0.58 + 0.20 * shear_hi) * min(dens / 0.08, 1.0)
            hi = 0.90 + 0.22 * shear_hi
            lo = 0.45 + 0.14 * shear_hi
            if d3 < 0.24:
                gam = min(0.95, gam * 1.40)
            elif d3 > hi:
                gam *= 0.10
            elif d3 > lo:
                gam *= 0.45
            uf = um + gam * (u3 - u2)
            vf = vm + gam * (v3 - v2)
        else:
            uf, vf = um, vm
    else:
        uf, vf = um, vm

    if not (np.isfinite(uf) and np.isfinite(vf)):
        return float(u0), float(v0)
    return float(np.clip(uf, -12.0, 12.0)), float(np.clip(vf, -12.0, 12.0))
