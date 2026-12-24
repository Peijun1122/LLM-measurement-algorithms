import numpy as np
from scipy import ndimage as nd

_FULL = 128
_N = 64
_K = (_FULL - _N) // 2
_C = (_N - 1) / 2.0


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(I, G):
    I = np.asarray(I, float)
    G = np.asarray(G, float)

    # Robustly remove a possibly illumination-scaled copy of the static
    # camera background.  The prior keeps the slope near one when G has
    # little structure.
    gc = G - float(np.median(G))
    ic = I - float(np.median(I))
    base = float((gc * gc).sum())
    a = 1.0
    if base > 1e-8:
        lam = 0.08 * base + 1e-6
        for _ in range(2):
            r = ic - a * gc
            med = float(np.median(r))
            sc = 1.4826 * float(np.median(np.abs(r - med))) + 1e-6
            w = 1.0 / (1.0 + (r / (2.5 * sc)) ** 2)
            den = float((w * gc * gc).sum()) + lam
            num = float((w * gc * ic).sum()) + lam
            a_new = num / den
            if np.isfinite(a_new):
                a = float(np.clip(a_new, 0.80, 1.20))

    D = I - a * G
    D -= float(np.median(D))
    D = D - nd.gaussian_filter(D, 6.0, mode="nearest")
    D -= float(np.median(D))
    return D


def _grad4(f):
    F = np.pad(f, ((2, 2), (2, 2)), mode="edge")
    gx = (
        -F[2:-2, 4:] + 8.0 * F[2:-2, 3:-1]
        - 8.0 * F[2:-2, 1:-3] + F[2:-2, :-4]
    ) / 12.0
    gy = (
        -F[4:, 2:-2] + 8.0 * F[3:-1, 2:-2]
        - 8.0 * F[1:-3, 2:-2] + F[:-4, 2:-2]
    ) / 12.0
    return gy, gx


def _coherency_weight(gxa, gya, gxb, gyb):
    qa = gxa * gxa + gya * gya
    qb = gxb * gxb + gyb * gyb
    ma = np.sqrt(qa)
    mb = np.sqrt(qb)
    dot = gxa * gxb + gya * gyb

    coh = np.clip(dot / (ma * mb + 1e-12), 0.0, 1.0)
    bal = np.clip(2.0 * np.minimum(ma, mb) / (ma + mb + 1e-12), 0.0, 1.0)

    qbar = 0.5 * (qa + qb)
    gm = float(np.median(np.sqrt(qbar + 1e-16)))
    prod = ma * mb
    absf = prod / (prod + gm * gm + 1e-12)
    gate = coh * bal * absf
    return 0.12 + 0.88 * gate


def _peaks(SA, SB, X, Y, sigw, maxn=5):
    r2 = (X - _C) ** 2 + (Y - _C) ** 2
    sw = np.exp(-r2 / (4.0 * sigw * sigw))
    a = SA * sw
    b = SB * sw
    a = a - a.mean()
    b = b - b.mean()

    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    c = _N // 2
    R = 10
    sub = C[c - R:c + R + 1, c - R:c + R + 1]
    mx = nd.maximum_filter(sub, size=3, mode="nearest")
    iy, ix = np.nonzero(sub == mx)
    if len(iy) == 0:
        return [(0.0, 0.0)]

    vals = sub[iy, ix]
    order = np.argsort(vals)[::-1]
    out = []
    for k in order:
        y = int(iy[k])
        x = int(ix[k])
        if y <= 0 or y >= 2 * R or x <= 0 or x >= 2 * R:
            continue
        gy = c - R + y
        gx = c - R + x
        sx = _p3(C[gy, gx - 1], C[gy, gx], C[gy, gx + 1])
        sy = _p3(C[gy - 1, gx], C[gy, gx], C[gy + 1, gx])
        out.append((float(x - R + sx), float(y - R + sy)))
        if len(out) >= maxn:
            break
    if not out:
        out.append((0.0, 0.0))
    return out


def _ncc(SAf, SBf, u, v, X, Y, sigw):
    xa = X - 0.5 * u
    ya = Y - 0.5 * v
    xb = X + 0.5 * u
    yb = Y + 0.5 * v
    valid = (
        (xa >= 1.0) & (xa <= _N - 2.0) &
        (ya >= 1.0) & (ya <= _N - 2.0) &
        (xb >= 1.0) & (xb <= _N - 2.0) &
        (yb >= 1.0) & (yb <= _N - 2.0)
    )
    r2 = (X - _C) ** 2 + (Y - _C) ** 2
    w = np.exp(-r2 / (2.0 * sigw * sigw)) * valid.astype(float)
    ws = float(w.sum())
    if ws < 1e-9:
        return -2.0

    wa = nd.map_coordinates(
        SAf, [ya, xa], order=3, mode="nearest", prefilter=False
    )
    wb = nd.map_coordinates(
        SBf, [yb, xb], order=3, mode="nearest", prefilter=False
    )

    ma = float((w * wa).sum() / ws)
    mb = float((w * wb).sum() / ws)
    da = wa - ma
    db = wb - mb
    va = float((w * da * da).sum())
    vb = float((w * db * db).sum())
    if va < 1e-14 or vb < 1e-14:
        return -2.0
    cov = float((w * da * db).sum())
    return cov / np.sqrt(va * vb + 1e-18)


def _affine_stage(SA, SB, p, blur, nit, X, Y, x, y, wsp, wsp_max, order=3):
    if blur > 0.0:
        a = nd.gaussian_filter(SA, blur, mode="nearest")
        b = nd.gaussian_filter(SB, blur, mode="nearest")
    else:
        a = SA
        b = SB

    SAf = nd.spline_filter(a, order=order, mode="nearest")
    SBf = nd.spline_filter(b, order=order, mode="nearest")

    for it in range(nit):
        U = p[0] + p[1] * x + p[2] * y
        V = p[3] + p[4] * x + p[5] * y
        xa = X - 0.5 * U
        ya = Y - 0.5 * V
        xb = X + 0.5 * U
        yb = Y + 0.5 * V

        wa = nd.map_coordinates(
            SAf, [ya, xa], order=order, mode="nearest", prefilter=False
        )
        wb = nd.map_coordinates(
            SBf, [yb, xb], order=order, mode="nearest", prefilter=False
        )

        valid = (
            (xa >= 1.0) & (xa <= _N - 2.0) &
            (ya >= 1.0) & (ya <= _N - 2.0) &
            (xb >= 1.0) & (xb <= _N - 2.0) &
            (yb >= 1.0) & (yb <= _N - 2.0)
        )
        ctr = valid & (wsp > 0.02 * wsp_max)
        if not np.any(ctr):
            break

        res = wb - wa
        res = res - float(np.median(res[ctr]))

        rr = res[ctr]
        mad = 1.4826 * float(np.median(np.abs(rr - np.median(rr))))
        amp_img = 0.5 * (np.abs(wa[ctr]) + np.abs(wb[ctr]))
        amp = float(np.percentile(amp_img, 95.0))
        sc = max(mad, 0.08 * amp, 1e-6)

        wr = 1.0 / (1.0 + (res / (2.5 * sc)) ** 2)
        w = wsp * valid.astype(float) * wr
        if float(w.sum()) < 1e-12:
            break

        gya, gxa = np.gradient(wa)
        gyb, gxb = np.gradient(wb)
        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)

        M = np.stack(
            [gx, gx * x, gx * y, gy, gy * x, gy * y], axis=-1
        ).reshape(-1, 6)
        wf = w.ravel()
        rf = res.ravel()
        H = M.T @ (M * wf[:, None])
        rhs = M.T @ (wf * rf)

        tr = float(np.trace(H)) + 1e-12
        if not np.isfinite(tr) or tr < 1e-14:
            break
        H = H + np.diag([
            1e-9 * tr, 4e-4 * tr, 4e-4 * tr,
            1e-9 * tr, 4e-4 * tr, 4e-4 * tr
        ])
        try:
            dp = -np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dp)):
            break

        dp[0] = np.clip(dp[0], -1.5, 1.5)
        dp[3] = np.clip(dp[3], -1.5, 1.5)
        dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.6, 0.6)
        p = p + dp
        if it >= 1 and abs(dp[0]) + abs(dp[3]) < 2e-3:
            break

    return p


def _dense_stage(SA, SB, U, V, blur, sigw, post, nit,
                 alpha, afloor, robk, step, X, Y, order=3,
                 use_coh=False):
    if blur > 0.0:
        a = nd.gaussian_filter(SA, blur, mode="nearest")
        b = nd.gaussian_filter(SB, blur, mode="nearest")
    else:
        a = SA
        b = SB

    SAf = nd.spline_filter(a, order=order, mode="nearest")
    SBf = nd.spline_filter(b, order=order, mode="nearest")
    hi = order >= 5

    for it in range(nit):
        xa = X - 0.5 * U
        ya = Y - 0.5 * V
        xb = X + 0.5 * U
        yb = Y + 0.5 * V

        wa = nd.map_coordinates(
            SAf, [ya, xa], order=order, mode="nearest", prefilter=False
        )
        wb = nd.map_coordinates(
            SBf, [yb, xb], order=order, mode="nearest", prefilter=False
        )

        valid = (
            (xa >= 1.0) & (xa <= _N - 2.0) &
            (ya >= 1.0) & (ya <= _N - 2.0) &
            (xb >= 1.0) & (xb <= _N - 2.0) &
            (yb >= 1.0) & (yb <= _N - 2.0)
        )
        if int(valid.sum()) < 180:
            break

        res = wb - wa
        res = res - float(np.median(res[valid]))

        amp_arr = 0.5 * (np.abs(wa[valid]) + np.abs(wb[valid]))
        amp = float(np.percentile(amp_arr, 95.0))
        if not np.isfinite(amp) or amp < 1e-8:
            break

        rr = res[valid]
        mad = 1.4826 * float(np.median(np.abs(rr - np.median(rr))))
        sc = max(mad, afloor * amp, 1e-7)

        wr = 1.0 / (1.0 + (res / (robk * sc)) ** 2)
        wv = valid.astype(float) * wr

        if hi:
            gya, gxa = _grad4(wa)
            gyb, gxb = _grad4(wb)
        else:
            gya, gxa = np.gradient(wa)
            gyb, gxb = np.gradient(wb)

        if hi and use_coh and it >= 1:
            wv = wv * _coherency_weight(gxa, gya, gxb, gyb)

        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)

        Hxx = nd.gaussian_filter(wv * gx * gx, sigw,
                                 mode="nearest", truncate=2.5)
        Hxy = nd.gaussian_filter(wv * gx * gy, sigw,
                                 mode="nearest", truncate=2.5)
        Hyy = nd.gaussian_filter(wv * gy * gy, sigw,
                                 mode="nearest", truncate=2.5)
        bx = nd.gaussian_filter(wv * gx * res, sigw,
                                mode="nearest", truncate=2.5)
        by = nd.gaussian_filter(wv * gy * res, sigw,
                                mode="nearest", truncate=2.5)

        tr = Hxx + Hyy
        tiny = (0.03 * amp) ** 2 + 1e-14
        lam = alpha * tr + tiny
        Axx = Hxx + lam
        Ayy = Hyy + lam
        det = Axx * Ayy - Hxy * Hxy
        good = det > (1e-12 * (Axx + Ayy) ** 2 + 1e-18)

        dx = np.zeros_like(U)
        dy = np.zeros_like(V)
        dx[good] = -((Ayy[good] * bx[good] - Hxy[good] * by[good])
                     / det[good])
        dy[good] = -((Axx[good] * by[good] - Hxy[good] * bx[good])
                     / det[good])

        conf = tr / (tr + (0.05 * amp) ** 2 + 1e-14)
        dx *= conf
        dy *= conf

        dx = np.clip(dx, -0.85, 0.85)
        dy = np.clip(dy, -0.85, 0.85)
        dx = nd.gaussian_filter(dx, post, mode="nearest", truncate=2.2)
        dy = nd.gaussian_filter(dy, post, mode="nearest", truncate=2.2)

        U = U + step * dx
        V = V + step * dy
        U = np.clip(U, -10.0, 10.0)
        V = np.clip(V, -10.0, 10.0)
        if not (np.all(np.isfinite(U)) and np.all(np.isfinite(V))):
            break

        duc = float(np.mean(step * dx[27:37, 27:37]))
        dvc = float(np.mean(step * dy[27:37, 27:37]))
        if it >= 1 and abs(duc) + abs(dvc) < 1.2e-3:
            break

    return U, V


def _central_refine(SAf, SBf, U, V, X, Y, order=5):
    sl = slice(12, 52)
    Xs = X[sl, sl]
    Ys = Y[sl, sl]
    Us = U[sl, sl]
    Vs = V[sl, sl]
    r2 = (Xs - _C) ** 2 + (Ys - _C) ** 2
    wpos = np.exp(-r2 / (2.0 * 6.0 * 6.0))
    region = r2 < 19.0 * 19.0

    du = 0.0
    dv = 0.0
    for it in range(4):
        xa = Xs - 0.5 * (Us + du)
        ya = Ys - 0.5 * (Vs + dv)
        xb = Xs + 0.5 * (Us + du)
        yb = Ys + 0.5 * (Vs + dv)

        valid = (
            region &
            (xa >= 1.0) & (xa <= _N - 2.0) &
            (ya >= 1.0) & (ya <= _N - 2.0) &
            (xb >= 1.0) & (xb <= _N - 2.0) &
            (yb >= 1.0) & (yb <= _N - 2.0)
        )
        if int(valid.sum()) < 150:
            break

        wa = nd.map_coordinates(
            SAf, [ya, xa], order=order, mode="nearest", prefilter=False
        )
        wb = nd.map_coordinates(
            SBf, [yb, xb], order=order, mode="nearest", prefilter=False
        )
        res = wb - wa
        res -= float(np.median(res[valid]))

        amp_arr = 0.5 * (np.abs(wa[valid]) + np.abs(wb[valid]))
        amp = float(np.percentile(amp_arr, 95.0))
        if not np.isfinite(amp) or amp < 1e-8:
            break

        rr = res[valid]
        mad = 1.4826 * float(np.median(np.abs(rr - np.median(rr))))
        sc = max(mad, 0.08 * amp, 1e-7)
        wr = 1.0 / (1.0 + (res / (3.0 * sc)) ** 2)

        gya, gxa = _grad4(wa)
        gyb, gxb = _grad4(wb)
        gt = _coherency_weight(gxa, gya, gxb, gyb)
        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)

        if it == 0:
            gate = 0.12 + 0.88 * gt
        else:
            gate = gt
        w = wpos * valid.astype(float) * wr * gate
        ws = float(w.sum())
        if ws < 1e-9:
            break
        wn = w / ws

        Hxx = float((wn * gx * gx).sum())
        Hxy = float((wn * gx * gy).sum())
        Hyy = float((wn * gy * gy).sum())
        bx = float((wn * gx * res).sum())
        by = float((wn * gy * res).sum())

        tr = Hxx + Hyy
        if not np.isfinite(tr) or tr < 1e-14:
            break
        tiny = (0.03 * amp) ** 2 + 1e-14
        lam = 0.022 * tr + tiny
        Axx = Hxx + lam
        Ayy = Hyy + lam
        det = Axx * Ayy - Hxy * Hxy
        if det <= 1e-12 * (Axx + Ayy) ** 2 + 1e-18:
            break

        dx = -(Ayy * bx - Hxy * by) / det
        dy = -(Axx * by - Hxy * bx) / det
        conf = tr / (tr + (0.05 * amp) ** 2 + 1e-14)
        dx = float(np.clip(0.75 * conf * dx, -0.6, 0.6))
        dy = float(np.clip(0.75 * conf * dy, -0.6, 0.6))
        du += dx
        dv += dy
        if not (np.isfinite(du) and np.isfinite(dv)):
            du = 0.0
            dv = 0.0
            break
        if it >= 1 and abs(dx) + abs(dy) < 1.0e-3:
            break

    if np.hypot(du, dv) > 1.2:
        return 0.0, 0.0
    return float(du), float(dv)


def estimate(A, B, G):
    A = np.asarray(A, float)[_K:_K + _N, _K:_K + _N]
    B = np.asarray(B, float)[_K:_K + _N, _K:_K + _N]
    G = np.asarray(G, float)[_K:_K + _N, _K:_K + _N]

    SA = _prep(A, G)
    SB = _prep(B, G)
    Y, X = np.mgrid[:_N, :_N].astype(float)

    cands = []
    for sig in (8.0, 14.0, 23.0):
        for u, v in _peaks(SA, SB, X, Y, sig, maxn=5):
            ok = True
            for uu, vv in cands:
                if (u - uu) ** 2 + (v - vv) ** 2 < 1.6 ** 2:
                    ok = False
                    break
            if ok:
                cands.append((u, v))
    if not cands:
        cands = [(0.0, 0.0)]

    SAf3 = nd.spline_filter(SA, order=3, mode="nearest")
    SBf3 = nd.spline_filter(SB, order=3, mode="nearest")

    best = cands[0]
    best_score = -1e9
    for u, v in cands:
        s1 = _ncc(SAf3, SBf3, u, v, X, Y, 7.0)
        s2 = _ncc(SAf3, SBf3, u, v, X, Y, 11.0)
        score = 0.62 * s1 + 0.38 * s2
        if score > best_score:
            best_score = score
            best = (u, v)

    u0, v0 = best
    x = (X - _C) / 10.0
    y = (Y - _C) / 10.0
    r2 = (X - _C) ** 2 + (Y - _C) ** 2
    wsp = np.exp(-r2 / (2.0 * 9.2 * 9.2))
    wsp_max = float(wsp.max())

    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
    for blur, nit, order in ((2.2, 4, 3), (1.0, 4, 3), (0.0, 5, 5)):
        p = _affine_stage(
            SA, SB, p, blur, nit, X, Y, x, y, wsp, wsp_max, order
        )

    U = p[0] + p[1] * x + p[2] * y
    V = p[3] + p[4] * x + p[5] * y

    U, V = _dense_stage(
        SA, SB, U, V, 0.65, 6.4, 1.00, 4,
        0.032, 0.17, 3.8, 0.68, X, Y, order=3, use_coh=False
    )
    U, V = _dense_stage(
        SA, SB, U, V, 0.00, 5.8, 0.80, 6,
        0.027, 0.10, 3.0, 0.74, X, Y, order=5, use_coh=True
    )

    u = float(np.mean(U[27:37, 27:37]))
    v = float(np.mean(V[27:37, 27:37]))

    SAf5 = nd.spline_filter(SA, order=5, mode="nearest")
    SBf5 = nd.spline_filter(SB, order=5, mode="nearest")
    du, dv = _central_refine(SAf5, SBf5, U, V, X, Y, order=5)
    return u + du, v + dv
