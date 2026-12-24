import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-14:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.7, 0.7))


def _corr_init(C, D, crop=64, sig=10.0, R=9):
    st = (128 - crop) // 2
    Cc = C[st:st + crop, st:st + crop]
    Dc = D[st:st + crop, st:st + crop]
    yy, xx = np.mgrid[:crop, :crop].astype(float)
    c = (crop - 1) / 2.0
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * sig * sig))
    a = (Cc - Cc.mean()) * w
    b = Dc - Dc.mean()
    corr = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    mid = crop // 2
    S = corr[mid - R:mid + R + 1, mid - R:mid + R + 1]
    iy, ix = np.unravel_index(np.argmax(S), S.shape)
    iy = int(min(max(iy, 1), 2 * R - 1))
    ix = int(min(max(ix, 1), 2 * R - 1))
    u = (ix - R) + _p3(S[iy, ix - 1], S[iy, ix], S[iy, ix + 1])
    v = (iy - R) + _p3(S[iy - 1, ix], S[iy, ix], S[iy + 1, ix])
    return float(u), float(v)


def _nbasis(deg):
    return 3 if deg == 1 else (6 if deg == 2 else 10)


def _basis(X, Y, deg):
    x = (X - 63.5) / 10.0
    y = (Y - 63.5) / 10.0
    one = np.ones_like(x)
    cols = [one, x, y]
    if deg >= 2:
        cols += [x * x, x * y, y * y]
    if deg >= 3:
        cols += [x * x * x, x * x * y, x * y * y, y * y * y]
    return np.stack(cols, axis=-1)


def _to_deg(p, old_deg, new_deg):
    mo = _nbasis(old_deg)
    mn = _nbasis(new_deg)
    out = np.zeros(2 * mn, dtype=float)
    out[:mo] = p[:mo]
    out[mn:mn + mo] = p[mo:2 * mo]
    return out


def _add_ridge(H, rhs, p, m, k, val):
    H[k, k] += val
    rhs[k] -= val * p[k]


def _fit_model(pyr, p0, sigw, deg, n=56, levels=None):
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)
    F3 = _basis(Xg, Yg, deg)
    m = F3.shape[-1]
    F = F3.reshape(-1, m)
    N = F.shape[0]
    p = np.asarray(p0, dtype=float).copy()

    rr = (Xg - 63.5) ** 2 + (Yg - 63.5) ** 2
    w0 = np.exp(-rr / (2.0 * sigw * sigw)).ravel()
    if levels is None:
        levels = pyr

    for af, bf, sg, iters, order in levels:
        a = af[st:st + n, st:st + n]
        ay, ax = np.gradient(a)
        axf = ax.ravel()
        ayf = ay.ravel()

        for _ in range(iters):
            U = (F @ p[:m]).reshape(n, n)
            V = (F @ p[m:2 * m]).reshape(n, n)
            yy, xx = Yg + V, Xg + U
            bw = nd.map_coordinates(bf, [yy, xx], order=order, mode='nearest')
            gy, gx = np.gradient(bw)
            r = bw - a

            inside = ((yy >= 0.0) & (yy <= 127.0) &
                      (xx >= 0.0) & (xx <= 127.0)).ravel()
            base = w0 * inside.astype(float)
            den = float(base.sum())
            if den < 20.0:
                break
            rf = r.ravel()
            off = float((base * rf).sum()) / den
            rf = rf - off
            rms = np.sqrt(float((base * rf * rf).sum()) / den) + 1e-9
            w = base / (1.0 + (rf / (2.4 * rms)) ** 2)

            gxf = 0.5 * (axf + gx.ravel())
            gyf = 0.5 * (ayf + gy.ravel())
            J = np.empty((N, 2 * m), dtype=float)
            J[:, :m] = gxf[:, None] * F
            J[:, m:] = gyf[:, None] * F
            H = J.T @ (J * w[:, None])
            rhs = -(J.T @ (w * rf))
            tr = float(np.trace(H)) / (2.0 * m) + 1e-12
            H[np.diag_indices(2 * m)] += 3e-5 * tr + 1e-12

            for k in (1, 2):
                for kk in (k, m + k):
                    _add_ridge(H, rhs, p, m, kk, 1e-4 * tr)
            if m >= 6:
                for k in (3, 4, 5):
                    for kk in (k, m + k):
                        _add_ridge(H, rhs, p, m, kk, 0.032 * tr)
            if m >= 10:
                for k in (6, 7, 8, 9):
                    for kk in (k, m + k):
                        _add_ridge(H, rhs, p, m, kk, 0.11 * tr)

            try:
                dp = np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp, _, _, _ = np.linalg.lstsq(H, rhs, rcond=None)
            if not np.all(np.isfinite(dp)):
                break

            dp[0] = np.clip(dp[0], -1.15, 1.15)
            dp[m] = np.clip(dp[m], -1.15, 1.15)
            dp[1:3] = np.clip(dp[1:3], -0.45, 0.45)
            dp[m + 1:m + 3] = np.clip(dp[m + 1:m + 3], -0.45, 0.45)
            if m >= 6:
                dp[3:6] = np.clip(dp[3:6], -0.20, 0.20)
                dp[m + 3:m + 6] = np.clip(dp[m + 3:m + 6], -0.20, 0.20)
            if m >= 10:
                dp[6:10] = np.clip(dp[6:10], -0.11, 0.11)
                dp[m + 6:m + 10] = np.clip(dp[m + 6:m + 10], -0.11, 0.11)

            p += dp
            if abs(dp[0]) + abs(dp[m]) < 5e-4:
                break
    return p


def _sym_refine(pyr, p0, sigw, deg, n=56):
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)
    F3 = _basis(Xg, Yg, deg)
    m = F3.shape[-1]
    F = F3.reshape(-1, m)
    N = F.shape[0]
    p = np.asarray(p0, dtype=float).copy()
    rr = (Xg - 63.5) ** 2 + (Yg - 63.5) ** 2
    w0 = np.exp(-rr / (2.0 * sigw * sigw)).ravel()

    for af, bf, sg, iters, order in pyr[1:]:
        n_it = 3 if sg < 0.5 else 2
        for _ in range(n_it):
            U = (F @ p[:m]).reshape(n, n)
            V = (F @ p[m:2 * m]).reshape(n, n)
            ys1, xs1 = Yg - 0.5 * V, Xg - 0.5 * U
            ys2, xs2 = Yg + 0.5 * V, Xg + 0.5 * U
            aw = nd.map_coordinates(af, [ys1, xs1], order=order, mode='nearest')
            bw = nd.map_coordinates(bf, [ys2, xs2], order=order, mode='nearest')
            ay, ax = np.gradient(aw)
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - aw

            inside = ((ys1 >= 0.0) & (ys1 <= 127.0) &
                      (xs1 >= 0.0) & (xs1 <= 127.0) &
                      (ys2 >= 0.0) & (ys2 <= 127.0) &
                      (xs2 >= 0.0) & (xs2 <= 127.0)).ravel()
            base = w0 * inside.astype(float)
            den = float(base.sum())
            if den < 20.0:
                break
            rf = r.ravel()
            off = float((base * rf).sum()) / den
            rf = rf - off
            rms = np.sqrt(float((base * rf * rf).sum()) / den) + 1e-9
            w = base / (1.0 + (rf / (2.4 * rms)) ** 2)

            gxf, gyf = gx.ravel(), gy.ravel()
            J = np.empty((N, 2 * m), dtype=float)
            J[:, :m] = gxf[:, None] * F
            J[:, m:] = gyf[:, None] * F
            H = J.T @ (J * w[:, None])
            rhs = -(J.T @ (w * rf))
            tr = float(np.trace(H)) / (2.0 * m) + 1e-12
            H[np.diag_indices(2 * m)] += 3e-5 * tr + 1e-12

            for k in (1, 2):
                for kk in (k, m + k):
                    _add_ridge(H, rhs, p, m, kk, 1e-4 * tr)
            if m >= 6:
                for k in (3, 4, 5):
                    for kk in (k, m + k):
                        _add_ridge(H, rhs, p, m, kk, 0.034 * tr)
            if m >= 10:
                for k in (6, 7, 8, 9):
                    for kk in (k, m + k):
                        _add_ridge(H, rhs, p, m, kk, 0.12 * tr)

            try:
                dp = np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp, _, _, _ = np.linalg.lstsq(H, rhs, rcond=None)
            if not np.all(np.isfinite(dp)):
                break

            dp[0] = np.clip(dp[0], -0.8, 0.8)
            dp[m] = np.clip(dp[m], -0.8, 0.8)
            dp[1:3] = np.clip(dp[1:3], -0.35, 0.35)
            dp[m + 1:m + 3] = np.clip(dp[m + 1:m + 3], -0.35, 0.35)
            if m >= 6:
                dp[3:6] = np.clip(dp[3:6], -0.16, 0.16)
                dp[m + 3:m + 6] = np.clip(dp[m + 3:m + 6], -0.16, 0.16)
            if m >= 10:
                dp[6:10] = np.clip(dp[6:10], -0.09, 0.09)
                dp[m + 6:m + 10] = np.clip(dp[m + 6:m + 10], -0.09, 0.09)

            p += dp
            if abs(dp[0]) + abs(dp[m]) < 5e-4:
                break
    return p


def _wscore(Cb, Db, p, deg, sig, n, mask):
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)
    F3 = _basis(Xg, Yg, deg)
    m = F3.shape[-1]
    U = F3 @ p[:m]
    V = F3 @ p[m:2 * m]
    yy, xx = Yg + V, Xg + U
    bw = nd.map_coordinates(Db, [yy, xx], order=3, mode='nearest')
    a = Cb[st:st + n, st:st + n]
    inside = ((yy >= 0.0) & (yy <= 127.0) &
              (xx >= 0.0) & (xx <= 127.0))
    mc = mask[st:st + n, st:st + n]
    w = np.exp(-((Xg - 63.5) ** 2 + (Yg - 63.5) ** 2) /
               (2.0 * sig * sig)) * inside * mc
    sw = float(w.sum()) + 1e-12
    ma = float((w * a).sum()) / sw
    mb = float((w * bw).sum()) / sw
    da = a - ma
    db = bw - mb
    va = float((w * da * da).sum())
    vb = float((w * db * db).sum())
    if va < 1e-12 or vb < 1e-12:
        return -1e9, 0.0
    cc = float((w * da * db).sum()) / np.sqrt(va * vb)
    if not np.isfinite(cc):
        return -1e9, 0.0
    return cc, va


def _score(Cb, Db, p, deg, noise2, mask):
    c_in, va_in = _wscore(Cb, Db, p, deg, 5.5, 48, mask)
    c_wide, va_wide = _wscore(Cb, Db, p, deg, 11.5, 72, mask)
    if (not np.isfinite(c_wide)) or c_wide < -1e8:
        return -1e9
    sig_in = max(va_in - noise2, 0.0)
    sig_wide = max(va_wide - noise2, 0.0)
    if c_in > -1e8 and sig_in > 0.07 * (sig_wide + 1e-12):
        return 0.64 * c_in + 0.36 * c_wide
    return c_wide


def _central_value(p, deg):
    idx = np.arange(59, 69, dtype=float)
    Xc, Yc = np.meshgrid(idx, idx)
    F = _basis(Xc, Yc, deg)
    m = F.shape[-1]
    return float(np.mean(F @ p[:m])), float(np.mean(F @ p[m:2 * m]))


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    P = A - G
    Q = B - G
    P = P - nd.gaussian_filter(P, 12.0, mode='nearest')
    Q = Q - nd.gaussian_filter(Q, 12.0, mode='nearest')
    P -= float(np.median(P))
    Q -= float(np.median(Q))

    Cb = nd.gaussian_filter(P, 0.55, mode='nearest') - \
         nd.gaussian_filter(P, 3.9, mode='nearest')
    Db = nd.gaussian_filter(Q, 0.55, mode='nearest') - \
         nd.gaussian_filter(Q, 3.9, mode='nearest')
    Cb -= float(np.median(Cb))
    Db -= float(np.median(Db))

    noise = 1.4826 * float(np.median(np.abs(Cb))) + 1e-9
    noise2 = noise * noise

    # Softly down-weight strong static camera structures still visible in G.
    bg = nd.gaussian_filter(G, 0.60, mode='nearest') - \
         nd.gaussian_filter(G, 4.0, mode='nearest')
    bg -= float(np.median(bg))
    madg = 1.4826 * float(np.median(np.abs(bg)))
    sd = float(np.std(Cb)) + 1e-12
    denm = max(2.5 * madg, 0.030 * sd, 1e-9)
    mask = 1.0 / (1.0 + (bg / denm) ** 2)
    mask = np.clip(mask, 0.12, 1.0)

    peak = float(np.percentile(Cb, 99.8))
    ratio = peak / noise
    if ratio < 7.0:
        fine_sg = 0.40
    elif ratio < 13.0:
        fine_sg = 0.31
    else:
        fine_sg = 0.23

    pyr = []
    for sg, iters, order in ((1.30, 4, 1),
                             (0.65, 4, 1),
                             (fine_sg, 4, 3)):
        af = nd.gaussian_filter(P, sg, mode='nearest')
        bf = nd.gaussian_filter(Q, sg, mode='nearest')
        pyr.append((af, bf, sg, iters, order))

    u_w, v_w = _corr_init(P, Q, crop=64, sig=10.0, R=9)
    u_l, v_l = _corr_init(Cb, Db, crop=48, sig=5.4, R=9)

    p_w0 = np.array([u_w, 0.0, 0.0, v_w, 0.0, 0.0], dtype=float)
    p_l0 = np.array([u_l, 0.0, 0.0, v_l, 0.0, 0.0], dtype=float)

    p_w = _fit_model(pyr, p_w0, 9.6, 1, n=60)
    p_l = _fit_model(pyr, p_l0, 5.7, 1, n=56)

    s_w = _score(Cb, Db, p_w, 1, noise2, mask)
    s_l = _score(Cb, Db, p_l, 1, noise2, mask)

    finite_l = np.isfinite(s_l) and s_l > -1e8
    finite_w = np.isfinite(s_w) and s_w > -1e8

    best_p = p_w
    best_s = -1e9
    best_deg = 1
    sigw_best = 9.6

    if finite_l and finite_w:
        uw, vw = p_w[0], p_w[3]
        ul, vl = p_l[0], p_l[3]
        dist = np.hypot(ul - uw, vl - vw)
        if dist < 0.55 and abs(s_l - s_w) < 0.0015:
            temp = 0.0008
            wl = 1.0 / (1.0 + np.exp(-(s_l - s_w) / temp))
            p_mix = wl * p_l + (1.0 - wl) * p_w
            s_mix = _score(Cb, Db, p_mix, 1, noise2, mask)
            if np.isfinite(s_mix) and s_mix >= max(s_l, s_w) - 0.0006:
                best_p, best_s = p_mix, s_mix
                sigw_best = wl * 5.7 + (1.0 - wl) * 9.6
            elif s_l > s_w:
                best_p, best_s, sigw_best = p_l, s_l, 5.7
            else:
                best_p, best_s, sigw_best = p_w, s_w, 9.6
        elif s_l > s_w:
            best_p, best_s, sigw_best = p_l, s_l, 5.7
        else:
            best_p, best_s, sigw_best = p_w, s_w, 9.6
    elif finite_l:
        best_p, best_s, sigw_best = p_l, s_l, 5.7
    elif finite_w:
        best_p, best_s, sigw_best = p_w, s_w, 9.6

    # Optional quadratic curvature, admitted only when alignment near the centre improves.
    sigw_q = float(np.clip(0.72 * sigw_best + 2.0, 6.2, 8.6))
    lev_q = [(af, bf, sg, 3, order) for (af, bf, sg, it, order) in pyr[1:]]
    p_q0 = _to_deg(best_p, best_deg, 2)
    p_q = _fit_model(pyr, p_q0, sigw_q, 2, n=56, levels=lev_q)
    s_q = _score(Cb, Db, p_q, 2, noise2, mask)
    uq, vq = _central_value(p_q, 2)
    ub, vb = _central_value(best_p, best_deg)
    if (np.isfinite(s_q) and s_q > best_s + 0.0005 and
            abs(uq - ub) < 1.25 and abs(vq - vb) < 1.25):
        best_p, best_s, best_deg = p_q, s_q, 2
        sigw_best = sigw_q

    # Optional cubic shape term with strong ridge; central odd moments vanish,
    # but it can absorb shear/vortex asymmetry that otherwise biases lower terms.
    sigw_c = float(np.clip(0.90 * sigw_best, 5.8, 8.0))
    lev_c = [(af, bf, sg, 2, order) for (af, bf, sg, it, order) in pyr[1:]]
    p_c0 = _to_deg(best_p, best_deg, 3)
    p_c = _fit_model(pyr, p_c0, sigw_c, 3, n=56, levels=lev_c)
    s_c = _score(Cb, Db, p_c, 3, noise2, mask)
    uc, vc = _central_value(p_c, 3)
    ub, vb = _central_value(best_p, best_deg)
    if (np.isfinite(s_c) and s_c > best_s + 0.0012 and
            abs(uc - ub) < 1.0 and abs(vc - vb) < 1.0):
        best_p, best_s, best_deg = p_c, s_c, 3
        sigw_best = sigw_c

    # Symmetric half-warp refinement cancels the leading interpolation bias.
    p_s = _sym_refine(pyr, best_p, sigw_best, best_deg, n=56)
    s_s = _score(Cb, Db, p_s, best_deg, noise2, mask)
    us, vs = _central_value(p_s, best_deg)
    ub, vb = _central_value(best_p, best_deg)
    if (np.isfinite(s_s) and s_s >= best_s - 0.0006 and
            abs(us - ub) < 1.25 and abs(vs - vb) < 1.25):
        u, v = us, vs
    else:
        u, v = ub, vb

    if (not np.isfinite(u)) or (not np.isfinite(v)) or \
            abs(u) > 12.0 or abs(v) > 12.0:
        u, v = u_w, v_w
    return float(u), float(v)
