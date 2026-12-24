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
    dx = 0.0
    dy = 0.0
    c0 = C[j, i]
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
    thr = bg + max(3.0 * mad, 0.55 * hmax)
    cand = np.argwhere((Cm == mx) & mask & (Cm > thr))

    if len(cand) == 0:
        ij = np.argwhere(mask)
        k = int(np.argmax(Cm[mask]))
        jj, ii = int(ij[k, 0]), int(ij[k, 1])
        dx, dy = _subpix(C, jj, ii)
        q = (max(hmax, 0.0) ** 1.5) * min(1.0, max(z, 0.0) / 4.0)
        return float(ii - R + dx), float(jj - R + dy), float(q)

    order = np.argsort(C[cand[:, 0], cand[:, 1]])[::-1]
    chosen = []
    for o in order:
        jj, ii = int(cand[o, 0]), int(cand[o, 1])
        if len(chosen) >= 4:
            break
        ok = True
        for (j0, i0, _) in chosen:
            if (jj - j0) ** 2 + (ii - i0) ** 2 < 2.2 ** 2:
                ok = False
                break
        if ok:
            chosen.append((jj, ii, float(C[jj, ii] - bg)))

    sw = 0.0
    sx = 0.0
    sy = 0.0
    for jj, ii, hh in chosen:
        if hh <= 1e-9:
            continue
        dx, dy = _subpix(C, jj, ii)
        wt = hh ** 1.5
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


def _run_grid(a, b, centers, preds, W, R, Nfft, limit):
    W2 = W // 2
    M = W + 2 * R
    hr = M // 2
    w = _make_weight(W)
    sw = float(w.sum()) + 1e-12

    wp = np.zeros((Nfft, Nfft), float)
    wp[:W, :W] = w[::-1, ::-1]
    FW = np.fft.rfft2(wp)

    sl = slice(W - 1, W + 2 * R)
    Us = np.zeros(len(centers), float)
    Vs = np.zeros(len(centers), float)
    Qs = np.zeros(len(centers), float)

    for k, (cx, cy) in enumerate(centers):
        pu, pv = preds[k]
        ix = int(np.rint(pu))
        iy = int(np.rint(pv))
        bx = int(cx) + ix
        by = int(cy) + iy

        A = a[int(cy) - W2:int(cy) + W2 + 1,
              int(cx) - W2:int(cx) + W2 + 1]
        B = b[by - hr:by + hr + 1, bx - hr:bx + hr + 1]
        if A.shape != (W, W) or B.shape != (M, M):
            Us[k], Vs[k] = float(pu), float(pv)
            Qs[k] = 0.0
            continue

        am = float((w * A).sum()) / sw
        Ac = A - am
        A0 = w * Ac
        SA2 = float((w * Ac * Ac).sum())

        if SA2 <= 1e-12:
            Us[k], Vs[k] = float(pu), float(pv)
            Qs[k] = 0.0
            continue

        PA = np.zeros((Nfft, Nfft), float)
        PB = np.zeros((Nfft, Nfft), float)
        PB2 = np.zeros((Nfft, Nfft), float)
        PA[:W, :W] = A0[::-1, ::-1]
        PB[:M, :M] = B
        PB2[:M, :M] = B * B

        FB = np.fft.rfft2(PB)
        FB2 = np.fft.rfft2(PB2)
        FA = np.fft.rfft2(PA)

        Nconv = np.fft.irfft2(FB * FA, s=(Nfft, Nfft))[sl, sl]
        S1 = np.fft.irfft2(FB * FW, s=(Nfft, Nfft))[sl, sl]
        S2 = np.fft.irfft2(FB2 * FW, s=(Nfft, Nfft))[sl, sl]

        Bvar = S2 - (S1 * S1) / sw
        Bvar = np.maximum(Bvar, 0.0)
        den = np.sqrt(SA2 * Bvar + 1e-12)
        C = Nconv / den

        ru, rv, q = _extract(C, R, limit)
        Us[k] = ix + ru
        Vs[k] = iy + rv
        Qs[k] = q

    return Us, Vs, Qs


def _phi(X, Y, quad):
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
            reg[1:3] = 1.5e-3 * avg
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
        sc = max(0.35, sc)
        rob = 1.0 / (1.0 + (rho / (2.4 * sc)) ** 2)
        w = base * rob

    return cu, cv, float(np.sum(base))


def _eval_field(cu, cv, X, Y, quad):
    phi = _phi(X, Y, quad)
    return phi @ cu, phi @ cv


def _center_mean(cu, cv, quad):
    mx2 = 8.25 / 400.0
    if quad and len(cu) >= 6:
        uc = float(cu[0] + (cu[3] + cu[5]) * mx2)
        vc = float(cv[0] + (cv[3] + cv[5]) * mx2)
    else:
        uc = float(cu[0])
        vc = float(cv[0])
    return uc, vc


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)
    npart = _count_particles(a)

    coarse_axes = [36, 50, 64, 78, 92]
    coarse_centers = [(x, y) for y in coarse_axes for x in coarse_axes]
    zero_pred = [(0.0, 0.0)] * len(coarse_centers)

    Uc, Vc, Qc = _run_grid(a, b, coarse_centers, zero_pred,
                           W=37, R=10, Nfft=128, limit=8.8)

    Xc = np.array([p[0] for p in coarse_centers], float)
    Yc = np.array([p[1] for p in coarse_centers], float)
    ccu, ccv, _ = _fit_field(Xc, Yc, Uc, Vc, Qc, quad=True, h=33.0)

    fine_axes = [48, 56, 64, 72, 80]
    fine_centers = [(x, y) for y in fine_axes for x in fine_axes]
    Xf = np.array([p[0] for p in fine_centers], float)
    Yf = np.array([p[1] for p in fine_centers], float)

    pu, pv = _eval_field(ccu, ccv, Xf, Yf, quad=True)
    fine_pred = [(float(pu[i]), float(pv[i])) for i in range(len(Xf))]

    if npart >= 38:
        Wf, Nfft_f, hf = 21, 64, 17.0
    elif npart >= 14:
        Wf, Nfft_f, hf = 25, 64, 21.0
    else:
        Wf, Nfft_f, hf = 31, 128, 26.0

    Uf, Vf, Qf = _run_grid(a, b, fine_centers, fine_pred,
                           W=Wf, R=5, Nfft=Nfft_f, limit=5.2)

    ngood = int(np.count_nonzero((Qf > 1e-4) &
                                (((Xf - 63.5) ** 2 + (Yf - 63.5) ** 2) <= 24.0 ** 2)))
    use_quad = ngood >= 9
    fcu, fcv, _ = _fit_field(Xf, Yf, Uf, Vf, Qf, quad=use_quad, h=hf)

    fu, fv = _center_mean(fcu, fcv, use_quad)
    cu0, cv0 = _center_mean(ccu, ccv, True)

    alpha = float(np.clip((ngood - 1.0) / 5.0, 0.0, 1.0))
    if np.hypot(fu - cu0, fv - cv0) > 2.5 and ngood < 8:
        alpha *= 0.5

    ans_u = alpha * fu + (1.0 - alpha) * cu0
    ans_v = alpha * fv + (1.0 - alpha) * cv0
    ans_u = float(np.clip(ans_u, -9.2, 9.2))
    ans_v = float(np.clip(ans_v, -9.2, 9.2))
    return ans_u, ans_v
