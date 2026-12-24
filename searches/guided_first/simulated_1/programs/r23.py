import numpy as np
from scipy import ndimage as nd

CX = CY = 63.5
DELTA = np.sqrt(8.25)
GL_X = 3.853
GL_SIDE = 5.0 / 18.0
GL_MID = 4.0 / 9.0


def _sub3(C, ky, kx):
    vals = []
    for a in (C[ky, kx - 1:kx + 2], C[ky - 1:ky + 2, kx]):
        mn = float(a.min())
        sc = max(float(a.max()) - mn, 1e-12)
        eps = 1e-6 * sc + 1e-12
        l = np.log(np.maximum(a - mn, 0.0) + eps)
        den = float(l[0] - 2.0 * l[1] + l[2])
        if den >= -1e-12:
            vals.append(0.0)
        else:
            vals.append(float(np.clip(0.5 * (l[0] - l[2]) / den, -0.7, 0.7)))
    return vals[0], vals[1]


def _prep(I, G):
    d = np.asarray(I, float) - np.asarray(G, float)
    return (
        nd.gaussian_filter(d, 0.55, mode='nearest')
        - nd.gaussian_filter(d, 4.0, mode='nearest')
    )


def _fallback(PA, PB):
    yy, xx = np.mgrid[:128, :128].astype(float)
    w = np.exp(-((xx - CX) ** 2 + (yy - CY) ** 2) / (2.0 * 28.0 ** 2))
    a = PA * w
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(PB)).real
    )
    R = 9
    Z = C[64 - R:64 + R + 1, 64 - R:64 + R + 1]
    j, i = np.unravel_index(np.argmax(Z), Z.shape)
    ky, kx = 64 - R + int(j), 64 - R + int(i)
    fx, fy = _sub3(C, ky, kx)
    return (
        float(np.clip(kx - 64 + fx, -9.2, 9.2)),
        float(np.clip(ky - 64 + fy, -9.2, 9.2)),
    )


def _detect(PA):
    S = nd.gaussian_filter(PA, 0.40, mode='nearest')
    med = float(np.median(S))
    sig = 1.4826 * float(np.median(np.abs(S - med))) + 1e-9
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    ys, xs = np.where((S == mx) & (S > med + 2.55 * sig))
    if len(xs) == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0), 0, sig

    rr = (xs - CX) ** 2 + (ys - CY) ** 2
    keep = (
        (rr <= 44.0 ** 2)
        & (xs >= 16) & (xs <= 111)
        & (ys >= 16) & (ys <= 111)
    )
    xs, ys = xs[keep], ys[keep]
    ndet = len(xs)
    if ndet == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0), 0, sig

    z = (S[ys, xs] - med) / sig
    if ndet > 320:
        idx = np.argpartition(z, -320)[-320:]
        xs, ys, z = xs[idx], ys[idx], z[idx]

    g = np.array([-1.0, 0.0, 1.0])
    gy = g[:, None]
    px, py, amp = [], [], []
    for x, y, zi in zip(xs, ys, z):
        p = S[y - 1:y + 2, x - 1:x + 2]
        if p.shape != (3, 3):
            continue
        b = float(p.min())
        w = np.maximum(p - b, 0.0)
        sw = float(w.sum())
        if sw <= 1e-12:
            ox = oy = 0.0
        else:
            ox = float(np.clip((w * g[None, :]).sum() / sw, -0.6, 0.6))
            oy = float(np.clip((w * gy).sum() / sw, -0.6, 0.6))
        px.append(float(x) + ox)
        py.append(float(y) + oy)
        amp.append(float(zi))
    return (
        np.asarray(px, float),
        np.asarray(py, float),
        np.asarray(amp, float),
        ndet,
        sig,
    )


def _coarse_field(PA, PB, dens):
    if dens >= 7.0:
        w = 18
    elif dens >= 3.0:
        w = 22
    else:
        w = 26
    R = 9
    wb = w + 2 * R
    M = 64
    half = (w - 1) * 0.5

    coords = []
    for dy in (-36, -24, -12, 0, 12, 24, 36):
        for dx in (-36, -24, -12, 0, 12, 24, 36):
            if dx * dx + dy * dy <= 40.0 * 40.0:
                coords.append((dx, dy))
    n = len(coords)
    Ast = np.zeros((n, M, M), float)
    Bst = np.zeros((n, M, M), float)
    hh = np.hanning(w)
    hann = np.outer(hh, hh)
    hsum = float(hann.sum()) + 1e-12

    for q, (dx, dy) in enumerate(coords):
        cx = CX + dx
        cy = CY + dy
        xa = int(round(cx - half))
        ya = int(round(cy - half))
        Ap = PA[ya:ya + w, xa:xa + w].copy()
        Ap -= float((Ap * hann).sum() / hsum)
        Ast[q, :w, :w] = Ap * hann
        Bst[q, :wb, :wb] = PB[ya - R:ya - R + wb, xa - R:xa - R + wb]

    FA = np.fft.rfft2(Ast, axes=(-2, -1))
    FB = np.fft.rfft2(Bst, axes=(-2, -1))
    C = np.fft.irfft2(np.conj(FA) * FB, s=(M, M), axes=(-2, -1))

    Z = C[:, R - 8:R + 9, R - 8:R + 9]
    flat = Z.reshape(n, -1)
    med = np.median(flat, axis=1)
    mad = 1.4826 * np.median(np.abs(flat - med[:, None]), axis=1) + 1e-12
    best = np.argmax(flat, axis=1)

    gx, gy, gu, gv, gq = [], [], [], [], []
    for q, (dx, dy) in enumerate(coords):
        j = int(best[q])
        rj, ci = j // 17, j % 17
        ky = R + rj - 8
        kx = R + ci - 8
        peak = float(C[q, ky, kx])
        zsc = (peak - med[q]) / mad[q]
        if zsc < 3.0:
            continue
        fx, fy = _sub3(C[q], ky, kx)
        uu = float(np.clip(kx - R + fx, -8.8, 8.8))
        vv = float(np.clip(ky - R + fy, -8.8, 8.6))
        gx.append(CX + dx)
        gy.append(CY + dy)
        gu.append(uu)
        gv.append(vv)
        gq.append(float(np.clip(zsc / 4.0, 0.3, 3.0)))
    return (
        np.asarray(gx), np.asarray(gy), np.asarray(gu),
        np.asarray(gv), np.asarray(gq),
    )


def _wmed(x, w):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    tot = float(cw[-1]) if len(cw) else 0.0
    if tot <= 1e-12:
        return float(np.median(x))
    k = int(np.searchsorted(cw, 0.5 * tot))
    k = min(max(k, 0), len(x) - 1)
    return float(x[o[k]])


def _solve_local(dx, dy, U, V, base, s, order):
    zx = dx / s
    zy = dy / s
    if order == 1:
        Bm = np.column_stack((np.ones(len(dx)), zx, zy))
    else:
        Bm = np.column_stack(
            (np.ones(len(dx)), zx, zy, zx * zx, zx * zy, zy * zy)
        )
    k = Bm.shape[1]
    mu = _wmed(U, base)
    mv = _wmed(V, base)
    rr = np.sqrt((U - mu) ** 2 + (V - mv) ** 2)
    rob = 1.0 / (1.0 + (rr / 2.4) ** 2)

    bu = bv = None
    for c in (1.3, 0.75, 0.48, 0.34):
        w = base * rob
        sw = float(w.sum())
        if sw <= 1e-12:
            return None, None
        H = Bm.T @ (Bm * w[:, None])
        tr = max(float(np.trace(H)), 1e-12)
        H[np.diag_indices(k)] += 1e-7 * tr / k + 1e-12
        if order == 2:
            H[3, 3] += 3e-4 * sw
            H[4, 4] += 3e-4 * sw
            H[5, 5] += 3e-4 * sw
        rhs = np.column_stack((Bm.T @ (w * U), Bm.T @ (w * V)))
        try:
            cf = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            return None, None
        bu, bv = cf[:, 0], cf[:, 1]
        ru = U - Bm @ bu
        rv = V - Bm @ bv
        rr = np.sqrt(ru * ru + rv * rv)
        rob = 1.0 / (1.0 + (rr / c) ** 2)

    if not (np.all(np.isfinite(bu)) and np.all(np.isfinite(bv))):
        return None, None
    return bu, bv


def _fit_local(X, Y, U, V, Q, qx, qy, order, smax=52.0, multi=False):
    dx = X - qx
    dy = Y - qy
    r2 = dx * dx + dy * dy
    cands = (4.6, 5.6, 6.8, 8.2, 10.0, 12.5, 16.0, 20.0, 25.0, 32.0, 40.0, 52.0)
    need_eff = 5.8 if order == 1 else 10.8
    need_cnt = 4 if order == 1 else 8
    chosen_s = None
    base = None
    neff0 = 0.0
    for s in cands:
        if s > smax + 1e-6:
            break
        b = Q * np.exp(-r2 / (2.0 * s * s))
        sw = float(b.sum())
        sw2 = float((b * b).sum()) + 1e-20
        neff = sw * sw / sw2
        cnt = int(np.sum(r2 <= (2.2 * s) ** 2))
        if neff >= need_eff and cnt >= need_cnt:
            chosen_s = s
            base = b
            neff0 = neff
            break
    if chosen_s is None:
        return None

    bu, bv = _solve_local(dx, dy, U, V, base, chosen_s, order)
    if bu is None:
        return None

    if order == 1 and multi and neff0 < 26.0:
        target = 1.50 * chosen_s
        s1 = None
        for ss in cands:
            if ss >= target - 1e-9:
                if ss <= smax + 1e-6:
                    s1 = ss
                break
        if s1 is not None:
            b1 = Q * np.exp(-r2 / (2.0 * s1 * s1))
            bu1, bv1 = _solve_local(dx, dy, U, V, b1, s1, order)
            if bu1 is not None:
                r = chosen_s / s1
                c1u = np.array([bu1[0], bu1[1] * r, bu1[2] * r], float)
                c1v = np.array([bv1[0], bv1[1] * r, bv1[2] * r], float)
                diff = float(np.hypot(c1u[0] - bu[0], c1v[0] - bv[0]))
                wmax = 0.52 if neff0 < 14.0 else 0.42
                w1 = wmax * float(np.exp(-(diff / 0.16) ** 2))
                if w1 > 0.03:
                    bu = (1.0 - w1) * bu + w1 * c1u
                    bv = (1.0 - w1) * bv + w1 * c1v

    if not (np.all(np.isfinite(bu)) and np.all(np.isfinite(bv))):
        return None
    return bu, bv, chosen_s


def _dense_refine(PA, PB, cu0, cv0, S=11.0, mask=None):
    yg, xg = np.mgrid[:128, :128].astype(float)
    dxg = xg - CX
    dyg = yg - CY
    r2g = dxg * dxg + dyg * dyg
    sel = r2g <= (2.10 * S) ** 2
    xg = xg[sel]
    yg = yg[sel]
    dxg = dxg[sel]
    dyg = dyg[sel]
    zx = dxg / S
    zy = dyg / S
    Bm = np.column_stack(
        (np.ones(len(zx)), zx, zy, zx * zx, zx * zy, zy * zy)
    )
    bsig = 0.96 * S
    base = np.exp(-(dxg * dxg + dyg * dyg) / (2.0 * bsig * bsig))
    ni = xg.astype(int)
    nj = yg.astype(int)
    if mask is None:
        mfac = np.ones(len(xg), float)
    else:
        mfac = 0.10 + 0.90 * mask[nj, ni]

    cu = np.asarray(cu0, float).copy()
    cv = np.asarray(cv0, float).copy()
    if len(cu) < 6:
        cu = np.pad(cu, (0, 6 - len(cu)))
    if len(cv) < 6:
        cv = np.pad(cv, (0, 6 - len(cv)))

    for sg, its in ((0.95, 4), (0.38, 3)):
        aa = nd.gaussian_filter(PA, sg, mode='nearest')
        bb = nd.gaussian_filter(PB, sg, mode='nearest')
        by, bx = np.gradient(bb, axis=0), np.gradient(bb, axis=1)
        av = aa[nj, ni]
        meda = float(np.median(av))
        mada = 1.4826 * float(np.median(np.abs(av - meda))) + 1e-9
        iw = 0.22 + 0.78 * np.clip((av - meda) / (2.8 * mada), 0.0, 1.6)
        wb = base * iw * mfac

        for _ in range(its):
            U = Bm @ cu
            V = Bm @ cv
            xx = xg + U
            yy = yg + V
            ins = (
                (xx >= 2.0) & (xx <= 125.0)
                & (yy >= 2.0) & (yy <= 125.0)
            )
            if int(ins.sum()) < 40:
                break
            yf = yy.ravel()
            xf = xx.ravel()
            bw = nd.map_coordinates(bb, [yf, xf], order=3, mode='nearest')
            gx = nd.map_coordinates(bx, [yf, xf], order=3, mode='nearest')
            gy = nd.map_coordinates(by, [yf, xf], order=3, mode='nearest')
            r = bw - av

            rr = r[ins]
            medr = float(np.median(rr))
            madr = 1.4826 * float(np.median(np.abs(rr - medr))) + 1e-9
            c = max(2.0 * madr, 0.03)
            rho = 1.0 / (1.0 + (r / c) ** 2)
            w = wb * rho * ins
            sw = float(w.sum())
            if sw <= 1e-10:
                break

            J = np.concatenate((gx[:, None] * Bm, gy[:, None] * Bm), axis=1)
            H = J.T @ (J * w[:, None])
            rhs = J.T @ (w * r)
            dim = H.shape[0]
            tr = float(np.trace(H))
            if not np.isfinite(tr) or tr <= 1e-12:
                break
            H[np.diag_indices(dim)] += 2.0e-4 * tr / dim + 1e-10
            qi = [3, 4, 5, 9, 10, 11]
            H[qi, qi] += max(0.008 * sw, 1e-9)
            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -0.40, 0.40)
            dp[6] = np.clip(dp[6], -0.40, 0.40)
            dp[[1, 2, 7, 8]] = np.clip(dp[[1, 2, 7, 8]], -0.24, 0.24)
            dp[[3, 4, 5, 9, 10, 11]] = np.clip(
                dp[[3, 4, 5, 9, 10, 11]], -0.075, 0.075
            )
            cu += dp[:6]
            cv += dp[6:]
            if float(np.max(np.abs(dp))) < 0.0015:
                break

    aa = nd.gaussian_filter(PA, 0.38, mode='nearest')
    bb = nd.gaussian_filter(PB, 0.38, mode='nearest')
    av = aa[nj, ni]
    U = Bm @ cu
    V = Bm @ cv
    xx = xg + U
    yy = yg + V
    ins = (
        (xx >= 2.0) & (xx <= 125.0)
        & (yy >= 2.0) & (yy <= 125.0)
    )
    wfin = base * ins * mfac
    sw = float(wfin.sum())
    corr = -1.0
    if sw > 1e-9 and int(ins.sum()) > 40:
        bw = nd.map_coordinates(
            bb, [yy.ravel(), xx.ravel()], order=3, mode='nearest'
        )
        ma = float((wfin * av).sum() / sw)
        mb = float((wfin * bw).sum() / sw)
        da = av - ma
        db = bw - mb
        va = float((wfin * da * da).sum())
        vb = float((wfin * db * db).sum())
        if va > 1e-12 and vb > 1e-12:
            corr = float((wfin * da * db).sum() / np.sqrt(va * vb))

    fac = 8.25 / (S * S)
    uu = float(cu[0] + (cu[3] + cu[5]) * fac)
    vv = float(cv[0] + (cv[3] + cv[5]) * fac)
    return uu, vv, corr, cu, cv


def _rescale_coeff(c, ratio):
    c = np.pad(np.asarray(c, float), (0, max(0, 6 - len(c))))
    r = float(ratio)
    return np.array(
        [c[0], c[1] * r, c[2] * r,
         c[3] * r * r, c[4] * r * r, c[5] * r * r],
        float,
    )


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    punx, puny, az, ndet, sigp = _detect(PA)
    n = len(punx)
    if n < 4:
        return _fallback(PA, PB)

    dens = 100.0 * ndet / (np.pi * 44.0 * 44.0)
    gx, gy, gu, gv, gq = _coarse_field(PA, PB, dens)
    if len(gx) < 3:
        return _fallback(PA, PB)

    d2 = (
        (punx[:, None] - gx[None, :]) ** 2
        + (puny[:, None] - gy[None, :]) ** 2
    )
    K = min(4, len(gx))
    if K < len(gx):
        order = np.argpartition(d2, K - 1, axis=1)[:, :K]
    else:
        order = np.tile(np.arange(len(gx)), (n, 1))
    dd = np.take_along_axis(d2, order, axis=1)
    ww = np.take_along_axis(np.tile(gq, (n, 1)), order, axis=1) / (dd + 42.0)
    sw = ww.sum(axis=1) + 1e-12
    pu = (
        ww * np.take_along_axis(np.tile(gu, (n, 1)), order, axis=1)
    ).sum(axis=1) / sw
    pv = (
        ww * np.take_along_axis(np.tile(gv, (n, 1)), order, axis=1)
    ).sum(axis=1) / sw
    pu = np.clip(pu, -8.5, 8.5)
    pv = np.clip(pv, -8.5, 8.5)

    xa = np.rint(punx).astype(int)
    ya = np.rint(puny).astype(int)
    dxc = (punx - xa)[:, None, None]
    dyc = (puny - ya)[:, None, None]

    h = 4
    oy, ox = np.mgrid[-h:h + 1, -h:h + 1].astype(float)

    # Center every patch weight on the sub-pixel particle centroid.  This stops
    # rounding of the particle location from giving neighbours extra weight.
    rxw = ox[None, :, :] - dxc
    ryw = oy[None, :, :] - dyc
    Wc = np.exp(-(rxw * rxw + ryw * ryw) / (2.0 * 1.90 ** 2))
    Wc /= Wc.sum(axis=(1, 2), keepdims=True) + 1e-12
    Wl_t = np.exp(-(rxw * rxw + ryw * ryw) / (2.0 * 1.08 ** 2))
    Wl_t /= Wl_t.sum(axis=(1, 2), keepdims=True) + 1e-12
    Wl_w = np.exp(-(rxw * rxw + ryw * ryw) / (2.0 * 1.28 ** 2))
    Wl_w /= Wl_w.sum(axis=(1, 2), keepdims=True) + 1e-12

    YI = ya[:, None, None] + oy[None, :, :].astype(int)
    XI = xa[:, None, None] + ox[None, :, :].astype(int)
    P = PA[YI, XI]
    Pm = (P * Wc).sum(axis=(1, 2), keepdims=True)
    Pc = P - Pm
    Pvar = (Wc * Pc * Pc).sum(axis=(1, 2)) + 1e-12

    base_u = np.clip(np.rint(pu).astype(int), -8, 8)
    base_v = np.clip(np.rint(pv).astype(int), -8, 8)

    R = 4
    side = 2 * R + 1
    Csurf = np.full((n, side, side), -1.0, float)
    best_score = np.full(n, -1e9, float)
    bu_idx = np.zeros(n, int)
    bv_idx = np.zeros(n, int)

    for iv in range(side):
        rv = iv - R
        for iu in range(side):
            ru = iu - R
            cy = YI + (base_v + rv)[:, None, None]
            cx = XI + (base_u + ru)[:, None, None]
            Q = PB[cy, cx]
            Qm = (Q * Wc).sum(axis=(1, 2), keepdims=True)
            Qc = Q - Qm
            Qvar = (Wc * Qc * Qc).sum(axis=(1, 2)) + 1e-12
            num = (Wc * Pc * Qc).sum(axis=(1, 2))
            corr = num / np.sqrt(Pvar * Qvar)
            Csurf[:, iv, iu] = corr
            pred_err = (
                (base_v + rv - pv) ** 2 + (base_u + ru - pu) ** 2
            )
            score = corr - 0.010 * pred_err
            upd = score > best_score
            best_score[upd] = score[upd]
            bu_idx[upd] = iu
            bv_idx[upd] = iv

    ig, jg = np.mgrid[0:side, 0:side]
    du_i = ig[None, :, :] - bv_idx[:, None, None]
    du_j = jg[None, :, :] - bu_idx[:, None, None]
    far = (du_i * du_i + du_j * du_j) >= 4
    second = np.where(far, Csurf, -1.0).max(axis=(1, 2))
    rawbest = Csurf[np.arange(n), bv_idx, bu_idx]
    amb = np.clip(
        1.0 - 0.65 * np.maximum(second, 0.0) / np.maximum(rawbest, 1e-6),
        0.25, 1.0
    )

    ar = np.arange(n)
    cm = Csurf[ar, bv_idx, bu_idx]
    dxp = np.zeros(n, float)
    dyp = np.zeros(n, float)
    okx = (bu_idx > 0) & (bu_idx < side - 1)
    oky = (bv_idx > 0) & (bv_idx < side - 1)
    if np.any(okx):
        cx = np.clip(bu_idx[okx], 1, side - 2)
        bvx = bv_idx[okx]
        cl = Csurf[okx, bvx, cx - 1]
        cr = Csurf[okx, bvx, cx + 1]
        den = cl - 2.0 * cm[okx] + cr
        goodx = den < -1e-9
        val = np.zeros(len(den), float)
        val[goodx] = 0.5 * (cl[goodx] - cr[goodx]) / den[goodx]
        dxp[okx] = np.where(goodx, np.clip(val, -0.6, 0.6), 0.0)
    if np.any(oky):
        cyi = np.clip(bv_idx[oky], 1, side - 2)
        bvy = bu_idx[oky]
        cu = Csurf[oky, cyi - 1, bvy]
        cd = Csurf[oky, cyi + 1, bvy]
        den = cu - 2.0 * cm[oky] + cd
        goody = den < -1e-9
        val = np.zeros(len(den), float)
        val[goody] = 0.5 * (cu[goody] - cd[goody]) / den[goody]
        dyp[oky] = np.where(goody, np.clip(val, -0.6, 0.6), 0.0)

    u = (base_u + bu_idx - R).astype(float) + dxp
    v = (base_v + bv_idx - R).astype(float) + dyp
    u_int = u.copy()
    v_int = v.copy()

    PBx = np.gradient(PB, axis=1)
    PBy = np.gradient(PB, axis=0)
    for it in range(3):
        Wl = Wl_w if it == 0 else Wl_t
        cl = 0.68 if it == 0 else 0.55
        Yc = YI + v[:, None, None]
        Xc = XI + u[:, None, None]
        yf = Yc.ravel()
        xf = Xc.ravel()
        Bw = nd.map_coordinates(PB, [yf, xf], order=3, mode='nearest').reshape(P.shape)
        gxx = nd.map_coordinates(PBx, [yf, xf], order=3, mode='nearest').reshape(P.shape)
        gyy = nd.map_coordinates(PBy, [yf, xf], order=3, mode='nearest').reshape(P.shape)
        rr = Bw - P
        hxx = (Wl * gxx * gxx).sum(axis=(1, 2))
        hxy = (Wl * gxx * gyy).sum(axis=(1, 2))
        hyy = (Wl * gyy * gyy).sum(axis=(1, 2))
        rx = (Wl * gxx * rr).sum(axis=(1, 2))
        ry = (Wl * gyy * rr).sum(axis=(1, 2))
        det = hxx * hyy - hxy * hxy
        det = np.where(np.abs(det) > 1e-14, det, 1e-14)
        du = np.clip((-rx * hyy + ry * hxy) / det, -cl, cl)
        dv = np.clip((rx * hxy - ry * hxx) / det, -cl, cl)
        u += np.where(np.isfinite(du), du, 0.0)
        v += np.where(np.isfinite(dv), dv, 0.0)

    Yc = YI + v[:, None, None]
    Xc = XI + u[:, None, None]
    Q = nd.map_coordinates(
        PB, [Yc.ravel(), Xc.ravel()], order=3, mode='nearest'
    ).reshape(P.shape)
    Qm = (Q * Wc).sum(axis=(1, 2), keepdims=True)
    Qc = Q - Qm
    Qvar = (Wc * Qc * Qc).sum(axis=(1, 2)) + 1e-12
    cfinal = (Wc * Pc * Qc).sum(axis=(1, 2)) / np.sqrt(Pvar * Qvar)

    jump = (u - u_int) ** 2 + (v - v_int) ** 2
    good = (
        np.isfinite(u + v + cfinal)
        & (cfinal > 0.20)
        & (cfinal > 0.35 * rawbest)
        & (jump < 1.5 ** 2)
        & (np.abs(u) <= 9.2) & (np.abs(v) <= 9.2)
    )
    if int(good.sum()) < 6:
        return _fallback(PA, PB)

    Xp = punx[good] - CX
    Yp = puny[good] - CY
    U = u[good]
    V = v[good]
    Qw = (
        np.clip(cfinal[good], 0.0, 1.0) ** 2
        * np.clip(az[good] / 2.5, 0.35, 1.8)
        * amb[good]
        * np.exp(-0.5 * (jump[good] / 0.95) ** 2)
    )

    bpx, bpy, _, _, _ = _detect(PB)
    if len(bpx) >= 4:
        tbx = punx[good] + u[good]
        tby = puny[good] + v[good]
        d2b = (
            (tbx[:, None] - bpx[None, :]) ** 2
            + (tby[:, None] - bpy[None, :]) ** 2
        )
        dmin = d2b.min(axis=1)
        cons = 0.45 + 0.55 * np.exp(-0.5 * dmin / (0.85 ** 2))
        Qw *= cons

    okq = np.isfinite(Qw) & (Qw > 1e-5)
    Xp, Yp, U, V, Qw = Xp[okq], Yp[okq], U[okq], V[okq], Qw[okq]
    if len(Xp) < 6:
        return _fallback(PA, PB)

    if len(Xp) >= 2:
        tb_x = Xp + U
        tb_y = Yp + V
        ordq = np.argsort(-Qw)
        for kk in range(1, len(ordq)):
            i = ordq[kk]
            prev = ordq[:kk]
            d2t = (tb_x[i] - tb_x[prev]) ** 2 + (tb_y[i] - tb_y[prev]) ** 2
            if float(d2t.min()) < 0.65 ** 2:
                Qw[i] *= 0.25

    nloc = int(np.sum(Xp * Xp + Yp * Yp <= 25.0 ** 2))
    dens_loc = 100.0 * nloc / (np.pi * 25.0 * 25.0)
    dens_use = 0.5 * dens + 0.5 * dens_loc

    nodes = ((-GL_X, GL_SIDE), (0.0, GL_MID), (GL_X, GL_SIDE))
    su = sv = 0.0
    max_s3 = 0.0
    ok3 = True
    for qy, wy in nodes:
        for qx, wx in nodes:
            fit = _fit_local(
                Xp, Yp, U, V, Qw, qx, qy, 1, smax=40.0, multi=True
            )
            if fit is None:
                ok3 = False
                break
            bu, bv, s = fit
            wgt = wx * wy
            su += wgt * float(bu[0])
            sv += wgt * float(bv[0])
            max_s3 = max(max_s3, s)
        if not ok3:
            break

    if ok3 and max_s3 <= 34.0:
        u0, v0 = float(su), float(sv)
    else:
        corner_est = []
        max_s = 0.0
        for oxq in (-DELTA, DELTA):
            for oyq in (-DELTA, DELTA):
                fit = _fit_local(
                    Xp, Yp, U, V, Qw, oxq, oyq, 1, smax=44.0, multi=True
                )
                if fit is None:
                    corner_est = []
                    break
                bu, bv, s = fit
                corner_est.append((float(bu[0]), float(bv[0])))
                max_s = max(max_s, s)
            if not corner_est:
                break

        if len(corner_est) == 4 and max_s <= 34.0:
            arr = np.asarray(corner_est, float)
            u0 = float(arr[:, 0].mean())
            v0 = float(arr[:, 1].mean())
        else:
            fit = _fit_local(
                Xp, Yp, U, V, Qw, 0.0, 0.0, 2, smax=70.0, multi=True
            )
            if fit is not None:
                bu, bv, s = fit
                fac = 8.25 / (s * s)
                u0 = float(bu[0] + (bu[3] + bu[5]) * fac)
                v0 = float(bv[0] + (bv[3] + bv[5]) * fac)
            else:
                fit = _fit_local(
                    Xp, Yp, U, V, Qw, 0.0, 0.0, 1, smax=70.0, multi=False
                )
                if fit is None:
                    return _fallback(PA, PB)
                bu, bv, _ = fit
                u0, v0 = float(bu[0]), float(bv[0])

    if not (np.isfinite(u0) and np.isfinite(v0)):
        return _fallback(PA, PB)

    fit2 = _fit_local(
        Xp, Yp, U, V, Qw, 0.0, 0.0, 2, smax=48.0, multi=False
    )
    if fit2 is not None:
        buq, bvq, sfq = fit2
        facq = 8.25 / (sfq * sfq)
        uq = float(buq[0] + (buq[3] + buq[5]) * facq)
        vq = float(bvq[0] + (bvq[3] + bvq[5]) * facq)
        if np.isfinite(uq) and np.isfinite(vq) and sfq <= 34.0:
            dq = float(np.hypot(uq - u0, vq - v0))
            wq = 0.0
            if dq < 0.045:
                wq = 0.22
            elif dq < 0.10:
                wq = 0.13
            if dens_use >= 4.0:
                wq *= 0.55
            elif dens_use < 1.5:
                wq = min(0.25, wq * 1.10)
            if wq > 0.0:
                u0 = (1.0 - wq) * u0 + wq * uq
                v0 = (1.0 - wq) * v0 + wq * vq

    delta = np.zeros((128, 128), float)
    xi = np.rint(punx).astype(int)
    yi = np.rint(puny).astype(int)
    np.add.at(delta, (yi, xi), 1.0)
    pmask = np.clip(
        nd.gaussian_filter(delta, 1.65, mode='nearest') / 0.058, 0.0, 1.0
    )

    if dens_use >= 6.2:
        S0 = 9.5
    elif dens_use >= 2.2:
        S0 = 10.8
    else:
        S0 = 12.1

    if fit2 is not None:
        bu, bv, sf = fit2
        r = S0 / sf
        cu0 = np.array([
            bu[0], bu[1] * r, bu[2] * r,
            bu[3] * r * r, bu[4] * r * r, bu[5] * r * r,
        ], float)
        cv0 = np.array([
            bv[0], bv[1] * r, bv[2] * r,
            bv[3] * r * r, bv[4] * r * r, bv[5] * r * r,
        ], float)
    else:
        fit1 = _fit_local(
            Xp, Yp, U, V, Qw, 0.0, 0.0, 1, smax=48.0, multi=False
        )
        if fit1 is not None:
            bu, bv, sf = fit1
            r = S0 / sf
            cu0 = np.array([bu[0], bu[1] * r, bu[2] * r, 0, 0, 0], float)
            cv0 = np.array([bv[0], bv[1] * r, bv[2] * r, 0, 0, 0], float)
        else:
            cu0 = np.array([u0, 0, 0, 0, 0, 0], float)
            cv0 = np.array([v0, 0, 0, 0, 0, 0], float)

    cu0 = np.clip(
        cu0,
        [-9.5, -5.0, -5.0, -2.0, -2.0, -2.0],
        [9.5, 5.0, 5.0, 2.0, 2.0, 2.0],
    )
    cv0 = np.clip(
        cv0,
        [-9.5, -5.0, -5.0, -2.0, -2.0, -2.0],
        [9.5, 5.0, 5.0, 2.0, 2.0, 2.0],
    )

    ud1, vd1, cd1, cu1, cv1 = _dense_refine(
        PA, PB, cu0, cv0, S=S0, mask=pmask
    )
    ud, vd, cd = ud1, vd1, cd1
    have2 = False
    cu2 = cv2 = None
    S1 = None
    ud2 = vd2 = cd2 = None

    if (
        dens_use >= 2.8
        and np.isfinite(ud1) and np.isfinite(vd1) and np.isfinite(cd1)
        and cd1 > 0.006
        and np.hypot(ud1 - u0, vd1 - v0) < 1.10
    ):
        S1 = max(7.6, S0 - 2.1)
        cu1s = _rescale_coeff(cu1, S1 / S0)
        cv1s = _rescale_coeff(cv1, S1 / S0)
        ud2, vd2, cd2, cu2, cv2 = _dense_refine(
            PA, PB, cu1s, cv1s, S=S1, mask=pmask
        )
        if np.isfinite(ud2) and np.isfinite(vd2) and np.isfinite(cd2):
            have2 = True
            delta_uv = float(np.hypot(ud2 - ud1, vd2 - vd1))
            if cd2 > 0.006 and delta_uv < 0.55:
                wf = 0.62 if dens_use >= 6.2 else 0.42
                wf *= max(0.25, 1.0 - delta_uv / 0.55)
                ud = (1.0 - wf) * ud1 + wf * ud2
                vd = (1.0 - wf) * vd1 + wf * vd2
                cd = max(cd1, cd2)

    # A third, tighter registration is useful only where particles are dense
    # enough and the two wider scales already agree.
    if (
        have2 and dens_use >= 5.0
        and np.isfinite(ud2) and np.isfinite(vd2) and np.isfinite(cd2)
        and cd2 > 0.012
        and np.hypot(ud2 - ud1, vd2 - vd1) < 0.42
    ):
        S2 = max(6.2, S1 - 1.9)
        cu2s = _rescale_coeff(cu2, S2 / S1)
        cv2s = _rescale_coeff(cv2, S2 / S1)
        ud3, vd3, cd3, _, _ = _dense_refine(
            PA, PB, cu2s, cv2s, S=S2, mask=pmask
        )
        if np.isfinite(ud3) and np.isfinite(vd3) and np.isfinite(cd3):
            d23 = float(np.hypot(ud3 - ud2, vd3 - vd2))
            if cd3 > 0.010 and d23 < 0.38:
                w3 = 0.34 if dens_use >= 8.0 else 0.26
                w3 *= max(0.30, 1.0 - d23 / 0.38)
                ud = (1.0 - w3) * ud + w3 * ud3
                vd = (1.0 - w3) * vd + w3 * vd3
                cd = max(cd, cd3)

    ufin, vfin = u0, v0
    if np.isfinite(ud) and np.isfinite(vd) and np.isfinite(cd):
        dd = float(np.hypot(ud - u0, vd - v0))
        if dd < 0.12 and cd > 0.020:
            a = 0.78
            ufin = (1.0 - a) * u0 + a * ud
            vfin = (1.0 - a) * v0 + a * vd
        elif dd < 0.30 and cd > 0.015:
            a = 0.62
            ufin = (1.0 - a) * u0 + a * ud
            vfin = (1.0 - a) * v0 + a * vd
        elif dd < 0.80 and cd > 0.055:
            a = 0.40
            ufin = (1.0 - a) * u0 + a * ud
            vfin = (1.0 - a) * v0 + a * vd
        elif dd < 1.40 and cd > 0.150:
            a = 0.20
            ufin = (1.0 - a) * u0 + a * ud
            vfin = (1.0 - a) * v0 + a * vd

    if not (np.isfinite(ufin) and np.isfinite(vfin)):
        return _fallback(PA, PB)
    return float(np.clip(ufin, -9.5, 9.5)), float(np.clip(vfin, -9.5, 9.5))
