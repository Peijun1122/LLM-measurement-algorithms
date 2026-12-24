import numpy as np
from scipy import ndimage as nd

CX = CY = 63.5
MAXD2 = 8.8 ** 2
GL = 30.0

_GX = np.tile(np.array([-2.0, -1.0, 0.0, 1.0, 2.0]), (5, 1))
_GY = np.tile(np.array([-2.0, -1.0, 0.0, 1.0, 2.0])[:, None], (1, 5))


def _prep(I, G):
    d = np.asarray(I, float) - np.asarray(G, float)
    return d - nd.gaussian_filter(d, 4.0)


def _centroids(P, rmax, cap):
    S = nd.gaussian_filter(P, 0.65)
    med = float(np.median(S))
    sig = 1.4826 * float(np.median(np.abs(S - med))) + 1e-9
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    ys, xs = np.where((S == mx) & (S > med + 2.9 * sig))
    if len(xs) == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)

    rr = (xs - CX) ** 2 + (ys - CY) ** 2
    keep = (
        (xs >= 2) & (xs <= 125) &
        (ys >= 2) & (ys <= 125) &
        (rr <= rmax * rmax)
    )
    ys, xs = ys[keep], xs[keep]
    if len(xs) == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)

    vals = S[ys, xs]
    if len(vals) > cap:
        idx = np.argpartition(vals, -cap)[-cap:]
        ys, xs, vals = ys[idx], xs[idx], vals[idx]

    px, py, st = [], [], []
    for y, x, v in zip(ys, xs, vals):
        patch = S[y - 2:y + 3, x - 2:x + 3]
        w = np.maximum(patch, 0.0)
        sw = float(w.sum())
        if sw <= 1e-12:
            continue
        px.append(float(x + (w * _GX).sum() / sw))
        py.append(float(y + (w * _GY).sum() / sw))
        st.append(max(float(v) - med, 0.0))
    return np.asarray(px, float), np.asarray(py, float), np.asarray(st, float)


def _parab(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _fallback(PA, PB):
    yy, xx = np.mgrid[:128, :128]
    w = np.exp(-((xx - CX) ** 2 + (yy - CY) ** 2) / (2.0 * 22.0 ** 2))
    a = PA * w
    b = PB - PB.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    R = 9
    Z = C[64 - R:64 + R + 1, 64 - R:64 + R + 1]
    j, i = np.unravel_index(np.argmax(Z), Z.shape)
    ky, kx = 64 - R + int(j), 64 - R + int(i)
    fx = _parab(float(C[ky, kx - 1]), float(C[ky, kx]), float(C[ky, kx + 1]))
    fy = _parab(float(C[ky - 1, kx]), float(C[ky, kx]), float(C[ky + 1, kx]))
    return float(kx - 64 + fx), float(ky - 64 + fy)


def _gather(ids, off):
    parts = []
    for ii in ids:
        a0, a1 = int(off[ii]), int(off[ii + 1])
        if a1 > a0:
            parts.append(np.arange(a0, a1))
    if not parts:
        return np.empty(0, int)
    return np.concatenate(parts)


def _fit_global(X, Y, U, V, base, order):
    n = len(X)
    need = 4 if order == 1 else 10
    if n < need:
        return None
    x = X / GL
    y = Y / GL
    if order == 1:
        M = np.column_stack((np.ones(n), x, y))
    else:
        M = np.column_stack((np.ones(n), x, y, x * x, x * y, y * y))

    rob = np.ones(n, float)
    bu = bv = None
    for it in range(6):
        w = base * rob
        sw = float(w.sum())
        if sw <= 1e-12:
            return None
        MW = M * w[:, None]
        H = M.T @ MW
        tr = max(float(np.trace(H)), 1e-12)
        k = H.shape[0]
        H[np.diag_indices_from(H)] += 1e-7 * tr + 1e-12
        if order == 2:
            H[3:, 3:] += (1e-6 * tr / k) * np.eye(3)
        rhs = np.column_stack((M.T @ (w * U), M.T @ (w * V)))
        try:
            coef = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            return None
        bu, bv = coef[:, 0], coef[:, 1]
        ru = U - M @ bu
        rv = V - M @ bv
        rr = np.sqrt(ru * ru + rv * rv)
        cc = 1.15 if it < 2 else 0.75
        rob = 1.0 / (1.0 + (rr / cc) ** 2)
    return bu, bv


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    Ax, Ay, Ast = _centroids(PA, 56.0, 1100)
    Bx, By, _ = _centroids(PB, 64.0, 1400)
    if len(Ax) < 4 or len(Bx) < 4:
        return _fallback(PA, PB)

    meds = float(np.median(Ast)) + 1e-9
    aw = np.clip(Ast / meds, 0.25, 3.0)

    dxm = Bx[None, :] - Ax[:, None]
    dym = By[None, :] - Ay[:, None]
    mask = dxm * dxm + dym * dym <= MAXD2
    owner, bidx = np.where(mask)
    if len(owner) < 8:
        return _fallback(PA, PB)

    du_all = dxm[owner, bidx]
    dv_all = dym[owner, bidx]
    del dxm, dym, mask

    counts = np.bincount(owner, minlength=len(Ax))
    off = np.concatenate(([0], np.cumsum(counts)))

    nA = len(Ax)
    centers = []
    for cy in range(-32, 33, 8):
        for cx in range(-32, 33, 8):
            if cx * cx + cy * cy <= 34.0 * 34.0:
                centers.append((cx, cy))

    XC, YC, UC, VC, QC = [], [], [], [], []
    KXX, KXY, KYY, RK = [], [], [], []

    for ox, oy in centers:
        cx = CX + ox
        cy = CY + oy
        r2 = (Ax - cx) ** 2 + (Ay - cy) ** 2

        kfit = min(20, nA)
        if nA > kfit:
            ids = np.argpartition(r2, kfit - 1)[:kfit]
            ids = ids[np.argsort(r2[ids])]
        else:
            ids = np.argsort(r2)
        if len(ids) == 0:
            continue

        rkfit = float(np.sqrt(np.max(r2[ids])))
        sig_sp = max(0.58 * rkfit, 2.5)

        kh = min(10, len(ids))
        ids_h = ids[:kh]
        rkh = float(np.sqrt(np.max(r2[ids_h])))
        sig_h = max(0.65 * rkh, 2.0)

        pidx_h = _gather(ids_h, off)
        if len(pidx_h) < 4:
            continue
        oh = owner[pidx_h]
        dxh = Ax[oh] - cx
        dyh = Ay[oh] - cy
        wh = aw[oh] * np.exp(
            -0.5 * ((dxh / sig_h) ** 2 + (dyh / sig_h) ** 2)
        )
        duh = du_all[pidx_h]
        dvh = dv_all[pidx_h]

        H, _, _ = np.histogram2d(
            duh, dvh, bins=36, range=[[-9.0, 9.0], [-9.0, 9.0]], weights=wh
        )
        Hs = nd.gaussian_filter(H, 0.8, mode='nearest')
        iu, iv = np.unravel_index(np.argmax(Hs), Hs.shape)
        d0u = -9.0 + (int(iu) + 0.5) * 0.5
        d0v = -9.0 + (int(iv) + 0.5) * 0.5

        for sm in (1.0, 0.7):
            rr2 = (duh - d0u) ** 2 + (dvh - d0v) ** 2
            ww = wh * np.exp(-rr2 / (2.0 * sm * sm))
            sw = float(ww.sum())
            if sw > 1e-12:
                d0u = float((ww * duh).sum() / sw)
                d0v = float((ww * dvh).sum() / sw)

        pidx = _gather(ids, off)
        if len(pidx) < 4:
            continue
        op = owner[pidx]
        dxp = Ax[op] - cx
        dyp = Ay[op] - cy
        wsp = aw[op] * np.exp(
            -0.5 * ((dxp / sig_sp) ** 2 + (dyp / sig_sp) ** 2)
        )
        duf = du_all[pidx]
        dvf = dv_all[pidx]

        M = np.column_stack(
            (np.ones(len(pidx)), dxp / 10.0, dyp / 10.0)
        )
        pu = np.array([d0u, 0.0, 0.0], float)
        pv = np.array([d0v, 0.0, 0.0], float)
        okfit = True

        for sg in (1.5, 1.0, 0.72, 0.55):
            pred_u = M @ pu
            pred_v = M @ pv
            rd2 = (duf - pred_u) ** 2 + (dvf - pred_v) ** 2
            w = wsp * np.exp(-rd2 / (2.0 * sg * sg))
            sw = float(w.sum())
            if sw <= 1e-12:
                okfit = False
                break
            Hm = M.T @ (M * w[:, None])
            Hm[0, 0] += 1e-10
            reg = 0.002 * sw + 1e-9
            Hm[1, 1] += reg
            Hm[2, 2] += reg
            rhs = np.column_stack(
                (M.T @ (w * duf), M.T @ (w * dvf))
            )
            try:
                sol = np.linalg.solve(Hm, rhs)
            except np.linalg.LinAlgError:
                okfit = False
                break
            pu = sol[:, 0].copy()
            pv = sol[:, 1].copy()
            pu[0] = np.clip(pu[0], -9.5, 9.5)
            pv[0] = np.clip(pv[0], -9.5, 9.5)
            pu[1:] = np.clip(pu[1:], -18.0, 18.0)
            pv[1:] = np.clip(pv[1:], -18.0, 18.0)

        if not okfit or not np.isfinite(pu[0]) or not np.isfinite(pv[0]):
            continue

        pred_u = M @ pu
        pred_v = M @ pv
        rd2 = (duf - pred_u) ** 2 + (dvf - pred_v) ** 2

        soft_q = np.exp(-rd2 / (2.0 * 0.65 * 0.65))
        softsum = np.bincount(op, weights=soft_q, minlength=nA)
        rsel = (Ax[ids] - cx) ** 2 + (Ay[ids] - cy) ** 2
        wAs = aw[ids] * np.exp(-0.5 * rsel / (sig_sp * sig_sp))
        den = float(wAs.sum())
        if den <= 1e-12:
            continue
        conf = 1.0 - np.exp(-softsum[ids])
        q = float((wAs * conf).sum() / den)
        if not np.isfinite(q) or q <= 0.02:
            continue

        soft_loc = np.exp(-rd2 / (2.0 * 0.55 * 0.55))
        wf_pair = wsp * soft_loc
        wi_all = np.bincount(op, weights=wf_pair, minlength=nA)
        wi = wi_all[ids]
        xl = Ax[ids] - cx
        yl = Ay[ids] - cy
        swi = float(wi.sum())

        kxx = kxy = kyy = 0.0
        if len(ids) >= 3 and swi > 1e-12:
            Ml = np.column_stack(
                (np.ones(len(ids)), xl / 10.0, yl / 10.0)
            )
            Hl = Ml.T @ (Ml * wi[:, None])
            trl = max(float(np.trace(Hl)), 1e-12)
            Hl[np.diag_indices_from(Hl)] += 1e-7 * trl + 1e-12
            regl = 0.002 * swi + 1e-9
            Hl[1, 1] += regl
            Hl[2, 2] += regl
            basis = np.column_stack((xl * xl, xl * yl, yl * yl))
            rhs_l = Ml.T @ (wi[:, None] * basis)
            try:
                cf = np.linalg.solve(Hl, rhs_l)
                kxx, kxy, kyy = float(cf[0, 0]), float(cf[0, 1]), float(cf[0, 2])
            except np.linalg.LinAlgError:
                kxx = kxy = kyy = 0.0

        XC.append(float(ox))
        YC.append(float(oy))
        UC.append(float(pu[0]))
        VC.append(float(pv[0]))
        QC.append(float(q))
        KXX.append(kxx)
        KXY.append(kxy)
        KYY.append(kyy)
        RK.append(rkfit)

    if len(XC) < 6:
        return _fallback(PA, PB)

    X = np.asarray(XC, float)
    Y = np.asarray(YC, float)
    U = np.asarray(UC, float)
    V = np.asarray(VC, float)
    Q = np.asarray(QC, float)
    KXX = np.asarray(KXX, float)
    KXY = np.asarray(KXY, float)
    KYY = np.asarray(KYY, float)
    Rk = np.asarray(RK, float)

    good = (
        np.isfinite(X) & np.isfinite(Y) &
        np.isfinite(U) & np.isfinite(V) &
        np.isfinite(Q) & (Q > 0.04)
    )
    if int(good.sum()) < 6:
        return _fallback(PA, PB)

    X, Y, U, V, Q = X[good], Y[good], U[good], V[good], Q[good]
    KXX, KXY, KYY, Rk = KXX[good], KXY[good], KYY[good], Rk[good]

    r2c = X * X + Y * Y
    rkmed = float(np.median(Rk)) if len(Rk) > 0 else 15.0
    smin = max(12.0, 0.90 * rkmed)
    scands = (12.0, 15.0, 19.0, 24.0, 30.0, 38.0, 48.0)

    chosen_s = 48.0
    order = 2 if len(X) >= 12 else 1
    for s in scands:
        if s < smin:
            continue
        wt = (Q ** 1.5) * np.exp(-r2c / (2.0 * s * s))
        sw = float(wt.sum())
        sw2 = float((wt * wt).sum()) + 1e-20
        neff = sw * sw / sw2
        if neff >= 14.0:
            chosen_s = s
            order = 2
            break
        if order == 1 and neff >= 8.0:
            chosen_s = s

    base = (Q ** 1.5) * np.exp(-r2c / (2.0 * chosen_s * chosen_s))
    fit = _fit_global(X, Y, U, V, base, order)
    if fit is None:
        return _fallback(PA, PB)
    bu, bv = fit

    if order == 2:
        U0, V0 = U.copy(), V.copy()
        for _ in range(2):
            au = bu[3] / (GL * GL)
            cu = bu[4] / (GL * GL)
            bqu = bu[5] / (GL * GL)
            av = bv[3] / (GL * GL)
            cv = bv[4] / (GL * GL)
            bqv = bv[5] / (GL * GL)
            Uc = U0 - (au * KXX + cu * KXY + bqu * KYY)
            Vc = V0 - (av * KXX + cv * KXY + bqv * KYY)
            fit2 = _fit_global(X, Y, Uc, Vc, base, 2)
            if fit2 is None:
                break
            bu, bv = fit2
        u = float(bu[0] + (8.25 / (GL * GL)) * (bu[3] + bu[5]))
        v = float(bv[0] + (8.25 / (GL * GL)) * (bv[3] + bv[5]))
    else:
        u = float(bu[0])
        v = float(bv[0])

    if not np.isfinite(u) or not np.isfinite(v):
        return _fallback(PA, PB)
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))
