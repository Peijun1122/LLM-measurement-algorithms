import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-14:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.7, 0.7))


def _corr_init(C, D, crop, sig, R=9):
    st = (128 - crop) // 2
    Ac = C[st:st + crop, st:st + crop]
    Bc = D[st:st + crop, st:st + crop]
    yy, xx = np.mgrid[:crop, :crop].astype(float)
    c = (crop - 1) / 2.0
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * sig * sig))
    a = (Ac - Ac.mean()) * w
    b = Bc - Bc.mean()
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


def _basis(X, Y, quad):
    x = (X - 63.5) / 10.0
    y = (Y - 63.5) / 10.0
    one = np.ones_like(x)
    if quad:
        return np.stack([one, x, y, x * x, x * y, y * y], axis=-1)
    return np.stack([one, x, y], axis=-1)


def _fit_model(pyr, p0, sigw, quad=False, n=56, levels=None):
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)
    F3 = _basis(Xg, Yg, quad)
    m = F3.shape[-1]
    F = F3.reshape(-1, m)
    N = F.shape[0]
    p = np.asarray(p0, dtype=float).copy()

    rr = (Xg - 63.5) ** 2 + (Yg - 63.5) ** 2
    w0 = np.exp(-rr / (2.0 * sigw * sigw)).ravel()

    if levels is None:
        levels = ((1.30, 3, 1), (0.65, 3, 1), (0.24, 3, 3))

    for af, bf, sg, iters, order in levels:
        a = af[st:st + n, st:st + n]
        ay, ax = np.gradient(a)
        axf = ax.ravel()
        ayf = ay.ravel()

        for _ in range(iters):
            pu = p[:m]
            pv = p[m:2 * m]
            U = (F @ pu).reshape(n, n)
            V = (F @ pv).reshape(n, n)
            yy = Yg + V
            xx = Xg + U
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
            rms = np.sqrt(float((base * rf * rf).sum()) / den) + 1e-9
            w = base / (1.0 + (rf / (2.3 * rms)) ** 2)

            gxf = 0.5 * (axf + gx.ravel())
            gyf = 0.5 * (ayf + gy.ravel())
            J = np.empty((N, 2 * m), dtype=float)
            J[:, :m] = gxf[:, None] * F
            J[:, m:] = gyf[:, None] * F

            Jw = J * w[:, None]
            H = J.T @ Jw
            rhs = -(J.T @ (w * rf))
            tr = float(np.trace(H)) / (2.0 * m) + 1e-12
            H[np.diag_indices(2 * m)] += 3e-5 * tr + 1e-12

            if quad:
                ridge = 0.030 * tr
                for k in (3, 4, 5, m + 3, m + 4, m + 5):
                    H[k, k] += ridge
                    rhs[k] -= ridge * p[k]
            else:
                slope_ridge = 1e-4 * tr
                for k in (1, 2, m + 1, m + 2):
                    H[k, k] += slope_ridge
                    rhs[k] -= slope_ridge * p[k]

            try:
                dp = np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp, _, _, _ = np.linalg.lstsq(H, rhs, rcond=None)
            if not np.all(np.isfinite(dp)):
                break

            dp[0] = np.clip(dp[0], -1.1, 1.1)
            dp[m] = np.clip(dp[m], -1.1, 1.1)
            dp[1:3] = np.clip(dp[1:3], -0.45, 0.45)
            dp[m + 1:m + 3] = np.clip(dp[m + 1:m + 3], -0.45, 0.45)
            if quad:
                for k in (3, 4, 5, m + 3, m + 4, m + 5):
                    dp[k] = np.clip(dp[k], -0.22, 0.22)

            p += dp
            if abs(dp[0]) + abs(dp[m]) < 5e-4:
                break
    return p


def _sym_refine(pyr, p0, sigw, quad=False, n=56):
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)
    F3 = _basis(Xg, Yg, quad)
    m = F3.shape[-1]
    F = F3.reshape(-1, m)
    N = F.shape[0]
    p = np.asarray(p0, dtype=float).copy()
    rr = (Xg - 63.5) ** 2 + (Yg - 63.5) ** 2
    w0 = np.exp(-rr / (2.0 * sigw * sigw)).ravel()

    # Use only the finer levels; p0 is already close.
    for af, bf, sg, iters, order in pyr:
        if sg > 0.8:
            continue
        for _ in range(max(2, iters - 1)):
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
            if quad:
                ridge = 0.030 * tr
                for k in (3, 4, 5, m + 3, m + 4, m + 5):
                    H[k, k] += ridge
                    rhs[k] -= ridge * p[k]
            try:
                dp = np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp, _, _, _ = np.linalg.lstsq(H, rhs, rcond=None)
            if not np.all(np.isfinite(dp)):
                break
            dp[0] = np.clip(dp[0], -0.9, 0.9)
            dp[m] = np.clip(dp[m], -0.9, 0.9)
            dp[1:3] = np.clip(dp[1:3], -0.4, 0.4)
            dp[m + 1:m + 3] = np.clip(dp[m + 1:m + 3], -0.4, 0.4)
            if quad:
                for k in (3, 4, 5, m + 3, m + 4, m + 5):
                    dp[k] = np.clip(dp[k], -0.18, 0.18)
            p += dp
            if abs(dp[0]) + abs(dp[m]) < 5e-4:
                break
    return p


def _eval_field(p, X, Y, quad):
    F3 = _basis(X, Y, quad)
    m = F3.shape[-1]
    U = F3 @ p[:m]
    V = F3 @ p[m:2 * m]
    return U, V


def _wscore(Cb, Db, p, quad, sig, n=44):
    st = (128 - n) // 2
    Yg, Xg = np.mgrid[st:st + n, st:st + n].astype(float)
    U, V = _eval_field(p, Xg, Yg, quad)
    bw = nd.map_coordinates(Db, [Yg + V, Xg + U], order=3, mode='nearest')
    a = Cb[st:st + n, st:st + n]
    w = np.exp(-((Xg - 63.5) ** 2 + (Yg - 63.5) ** 2) /
               (2.0 * sig * sig))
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


def _score(Cb, Db, p, quad, noise2):
    c_in, va_in = _wscore(Cb, Db, p, quad, 5.5)
    c_wide, va_wide = _wscore(Cb, Db, p, quad, 10.5)
    if not np.isfinite(c_wide):
        return -1e9
    sig_in = max(va_in - noise2, 0.0)
    sig_wide = max(va_wide - noise2, 0.0)
    if c_in < -1e8 or sig_in < 0.06 * (sig_wide + 1e-12):
        return c_wide
    return 0.68 * c_in + 0.32 * c_wide


def _to_quad(p):
    return np.array([p[0], p[1], p[2], 0.0, 0.0, 0.0,
                     p[3], p[4], p[5], 0.0, 0.0, 0.0], dtype=float)


def _central_value(p, quad):
    if quad:
        return (float(p[0] + 0.0825 * (p[3] + p[5])),
                float(p[6] + 0.0825 * (p[9] + p[11])))
    return float(p[0]), float(p[3])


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
         nd.gaussian_filter(P, 4.0, mode='nearest')
    Db = nd.gaussian_filter(Q, 0.55, mode='nearest') - \
         nd.gaussian_filter(Q, 4.0, mode='nearest')
    Cb -= float(np.median(Cb))
    Db -= float(np.median(Db))

    noise = 1.4826 * float(np.median(np.abs(Cb))) + 1e-9
    noise2 = noise * noise

    # Precompute the registration pyramid once and reuse for all hypotheses.
    spec = ((1.30, 3, 1), (0.65, 3, 1), (0.24, 3, 3))
    pyr = []
    for sg, iters, order in spec:
        af = nd.gaussian_filter(P, sg, mode='nearest')
        bf = nd.gaussian_filter(Q, sg, mode='nearest')
        pyr.append((af, bf, sg, iters, order))

    u_wide, v_wide = _corr_init(Cb, Db, crop=64, sig=10.0, R=9)
    u_loc, v_loc = _corr_init(Cb, Db, crop=48, sig=5.2, R=9)

    p_wide0 = np.array([u_wide, 0.0, 0.0, v_wide, 0.0, 0.0], dtype=float)
    p_loc0 = np.array([u_loc, 0.0, 0.0, v_loc, 0.0, 0.0], dtype=float)

    # Different spatial bandwidths are different hypotheses about what motion
    # belongs to the central 10x10 region.
    p_wide = _fit_model(pyr, p_wide0, sigw=9.2, quad=False, n=56)
    p_loc = _fit_model(pyr, p_loc0, sigw=5.4, quad=False, n=56)

    cand = [(False, p_wide), (False, p_loc)]
    scored = []
    for quad, p in cand:
        sc = _score(Cb, Db, p, quad, noise2)
        scored.append((sc, quad, p))

    scored.sort(key=lambda z: z[0], reverse=True)
    best_sc, best_quad, best_p = scored[0]

    # A local quadratic centered on the target is tried only when it clearly
    # improves particle alignment near the centre.
    p_q0 = _to_quad(best_p)
    lev_q = [(af, bf, sg, 3, order) for (af, bf, sg, it, order) in pyr
             if sg < 0.9]
    p_q = _fit_model(pyr, p_q0, sigw=8.4, quad=True, n=56, levels=lev_q)
    sq = _score(Cb, Db, p_q, True, noise2)
    uq, vq = _central_value(p_q, True)
    ua, va = _central_value(best_p, best_quad)
    if (np.isfinite(sq) and sq > best_sc + 0.0010 and
            abs(uq - ua) < 1.4 and abs(vq - va) < 1.4):
        best_sc, best_quad, best_p = sq, True, p_q

    # Symmetric half-warp refinement: A(X-U/2) against B(X+U/2) cancels the
    # leading interpolation bias of one-sided warping.
    symw = 5.4 if (best_quad is False and best_p is p_loc) else 8.6
    p_sym = _sym_refine(pyr, best_p, sigw=symw, quad=best_quad, n=56)
    ss = _score(Cb, Db, p_sym, best_quad, noise2)
    us, vs = _central_value(p_sym, best_quad)
    if (np.isfinite(ss) and ss >= best_sc - 0.00035 and
            abs(us - ua) < 1.5 and abs(vs - va) < 1.5):
        u, v = us, vs
    else:
        u, v = _central_value(best_p, best_quad)

    if (not np.isfinite(u)) or (not np.isfinite(v)) or \
            abs(u) > 12.0 or abs(v) > 12.0:
        u, v = u_wide, v_wide
    return float(u), float(v)
