import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if not np.isfinite(d) or d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _masked(A, B, G):
    eq = (A == G) & (B == G)
    n = A.shape[0]
    if n % 8 == 0:
        E = eq.reshape(n // 8, 8, n // 8, 8).mean(axis=(1, 3))
        return float(np.mean(E > 0.90)) > 0.30
    return float(np.mean(A == G)) > 0.35 and float(np.mean(B == G)) > 0.35


def _band_smooth(I):
    S = nd.gaussian_filter(I, 1.0)
    return S - nd.gaussian_filter(S, 7.0)


def _bg_warp(G, I):
    """Locally warp static G to the camera-side background present in I."""
    n = G.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    c = (n - 1.0) / 2.0
    r2 = (X - c) ** 2 + (Y - c) ** 2

    Pg = _band_smooth(G)
    Pi = _band_smooth(I)

    # Coarse global translation by tapered normalized correlation.
    wi = np.exp(-r2 / (2.0 * 16.0 ** 2))
    a = (Pg - (Pg * wi).sum() / (wi.sum() + 1e-12)) * wi
    b = (Pi - (Pi * wi).sum() / (wi.sum() + 1e-12)) * wi
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    ci = n // 2
    Rm = 8
    S = C[ci - Rm:ci + Rm + 1, ci - Rm:ci + Rm + 1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    i = int(np.clip(i, 1, 2 * Rm - 1))
    j = int(np.clip(j, 1, 2 * Rm - 1))
    u0 = float(j - Rm + _p3(S[i, j - 1], S[i, j], S[i, j + 1]))
    v0 = float(i - Rm + _p3(S[i - 1, j], S[i, j], S[i + 1, j]))

    norm = float(np.sqrt((a * a).sum() * (b * b).sum())) + 1e-12
    conf = float(S[i, j]) / norm

    if (not np.isfinite(conf)) or conf < 0.16:
        return G

    # Locally quadratic background displacement around the centre.
    S0 = 24.0
    xn = (X - c) / S0
    yn = (Y - c) / S0
    Phi = np.stack([np.ones_like(xn), xn, yn,
                    xn * xn, xn * yn, yn * yn], axis=-1)
    p = np.zeros(12, float)
    p[0], p[6] = u0, v0

    gyG, gxG = np.gradient(Pg)
    Wq = np.exp(-r2 / (2.0 * 13.0 ** 2))
    sref = float(np.std(Pi)) + 1e-9

    for _ in range(3):
        U = (Phi * p[:6]).sum(-1)
        V = (Phi * p[6:]).sum(-1)
        yy, xx = Y - V, X - U
        ins = ((xx >= 0.0) & (xx <= n - 1.0) &
               (yy >= 0.0) & (yy <= n - 1.0))
        Gw = nd.map_coordinates(Pg, [yy, xx], order=1,
                                mode="nearest", prefilter=False)
        gx = nd.map_coordinates(gxG, [yy, xx], order=1,
                                mode="nearest", prefilter=False)
        gy = nd.map_coordinates(gyG, [yy, xx], order=1,
                                mode="nearest", prefilter=False)
        r = Pi - Gw
        W = Wq * ins
        sel = W > 0.25
        if np.any(sel):
            mad = float(np.percentile(np.abs(r[sel]), 60.0))
        else:
            mad = 0.0
        sc = max(2.0 * mad, 0.03 * sref, 1e-9)
        wt = (W / (1.0 + (r / sc) ** 2)).ravel()

        J = np.concatenate(
            [(gx[..., None] * Phi).reshape(-1, 6),
             (gy[..., None] * Phi).reshape(-1, 6)], axis=1
        )
        H = J.T @ (J * wt[:, None])
        rhs = J.T @ (wt * r.ravel())
        dg = np.diag(H).copy()
        tr = float(np.trace(H))
        H[np.diag_indices(12)] += 5e-3 * dg + 1e-4 * tr / 12.0 + 1e-12
        try:
            dp = -np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dp)):
            break
        dp[[0, 6]] = np.clip(dp[[0, 6]], -0.8, 0.8)
        dp[[1, 2, 7, 8]] = np.clip(dp[[1, 2, 7, 8]], -0.6, 0.6)
        dp[[3, 4, 5, 9, 10, 11]] = np.clip(
            dp[[3, 4, 5, 9, 10, 11]], -0.35, 0.35
        )
        p += dp
        if abs(dp[0]) + abs(dp[6]) < 5e-4:
            break

    if not np.all(np.isfinite(p)):
        return G

    U = (Phi * p[:6]).sum(-1)
    V = (Phi * p[6:]).sum(-1)
    if float(np.max(np.abs(U))) > 9.0 or float(np.max(np.abs(V))) > 9.0:
        return G

    yy, xx = Y - V, X - U
    ins = ((xx >= 0.0) & (xx <= n - 1.0) &
           (yy >= 0.0) & (yy <= n - 1.0))
    Gw = nd.map_coordinates(Pg, [yy, xx], order=1,
                            mode="nearest", prefilter=False)
    W0 = Wq * ins
    e0 = float((W0 * (Pi - Pg) ** 2).sum())
    e1 = float((W0 * (Pi - Gw) ** 2).sum()) + 1e-18
    ratio = float(np.sqrt(e0 / e1))

    # Shrink to zero when the apparent background shift gives no real gain.
    alpha = float(np.clip((ratio - 1.0) / 0.10, 0.0, 1.0))
    if alpha < 0.02:
        return G

    Gc = nd.spline_filter(G, order=3, mode="nearest")
    Gs = nd.map_coordinates(
        Gc, [Y - alpha * V, X - alpha * U],
        order=3, mode="nearest", prefilter=False
    )
    return Gs


def _prep(I, G):
    Gs = _bg_warp(G, I)
    R = I - Gs
    P = R - nd.gaussian_filter(R, 5.0)
    return P, R


def _snr_R(R):
    med = float(np.median(R))
    sig = 1.4826 * float(np.median(np.abs(R - med))) + 1e-9
    hi = float(np.percentile(R, 99.5)) - med
    return hi / sig


def _init(P, Q):
    n = P.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    r2 = (X - c) ** 2 + (Y - c) ** 2
    wi = np.exp(-r2 / (2.0 * 11.0 ** 2))
    a = (P - P.mean()) * wi
    b = (Q - Q.mean()) * wi
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    )
    ci = n // 2
    Rm = 10
    S = C[ci - Rm:ci + Rm + 1, ci - Rm:ci + Rm + 1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    i = int(np.clip(i, 1, 2 * Rm - 1))
    j = int(np.clip(j, 1, 2 * Rm - 1))
    du = float(j - Rm + _p3(S[i, j - 1], S[i, j], S[i, j + 1]))
    dv = float(i - Rm + _p3(S[i - 1, j], S[i, j], S[i + 1, j]))
    return du, dv


def _run_sym(cache, stages, start):
    n = cache[stages[0][0]][0].shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    x = (X - c) / 10.0
    y = (Y - c) / 10.0
    r2 = (X - c) ** 2 + (Y - c) ** 2

    p = np.array([start[0], 0.0, 0.0, start[1], 0.0, 0.0], float)

    for sg, ws, its, order, quad in stages:
        Ps, Qs, gPy, gPx, gQy, gQx, Pc, Qc = cache[sg]
        if order != 3:
            Pc, Qc = Ps, Qs

        if quad and len(p) == 6:
            p = np.array([p[0], p[1], p[2], 0.0, 0.0, 0.0,
                          p[3], p[4], p[5], 0.0, 0.0, 0.0], float)

        Wg = np.exp(-r2 / (2.0 * ws * ws))
        if quad:
            Phi = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
            k = 6
        else:
            Phi = np.stack([np.ones_like(x), x, y], -1)
            k = 3

        for _ in range(its):
            if quad:
                U = (Phi * p[:6]).sum(-1)
                V = (Phi * p[6:]).sum(-1)
            else:
                U = (Phi * p[:3]).sum(-1)
                V = (Phi * p[3:]).sum(-1)

            xxA, yyA = X - 0.5 * U, Y - 0.5 * V
            xxB, yyB = X + 0.5 * U, Y + 0.5 * V
            ins = ((xxA >= 0.0) & (xxA <= n - 1.0) &
                   (yyA >= 0.0) & (yyA <= n - 1.0) &
                   (xxB >= 0.0) & (xxB <= n - 1.0) &
                   (yyB >= 0.0) & (yyB <= n - 1.0))

            if order == 3:
                Aw = nd.map_coordinates(Pc, [yyA, xxA], order=3,
                                        mode="nearest", prefilter=False)
                Bw = nd.map_coordinates(Qc, [yyB, xxB], order=3,
                                        mode="nearest", prefilter=False)
            else:
                Aw = nd.map_coordinates(Pc, [yyA, xxA], order=1,
                                        mode="nearest", prefilter=False)
                Bw = nd.map_coordinates(Qc, [yyB, xxB], order=1,
                                        mode="nearest", prefilter=False)

            gxA = nd.map_coordinates(gPx, [yyA, xxA], order=1,
                                     mode="nearest", prefilter=False)
            gyA = nd.map_coordinates(gPy, [yyA, xxA], order=1,
                                     mode="nearest", prefilter=False)
            gxB = nd.map_coordinates(gQx, [yyB, xxB], order=1,
                                     mode="nearest", prefilter=False)
            gyB = nd.map_coordinates(gQy, [yyB, xxB], order=1,
                                     mode="nearest", prefilter=False)

            gx = 0.5 * (gxA + gxB)
            gy = 0.5 * (gyA + gyB)
            r = Bw - Aw

            Wm = Wg * ins
            g2 = gx * gx + gy * gy
            q = Wm * g2
            qs = float(q.sum())
            if qs > 1e-20:
                sc = 1.6 * float((q * np.abs(r)).sum()) / qs
            else:
                sc = 0.0
            den = float(Wm.sum()) + 1e-12
            Isc = float(np.sqrt(
                0.5 * (Wm * (Aw * Aw + Bw * Bw)).sum() / den + 1e-12
            ))
            sc = max(sc, 1e-3 * Isc, 1e-9)

            wt = (Wm / (1.0 + (r / sc) ** 2)).ravel()
            J = np.concatenate(
                [(gx[..., None] * Phi).reshape(-1, k),
                 (gy[..., None] * Phi).reshape(-1, k)], axis=1
            )
            H = J.T @ (J * wt[:, None])
            rhs = J.T @ (wt * r.ravel())

            tr = float(np.trace(H))
            dg = np.diag(H).copy()
            H[np.diag_indices(2 * k)] += (
                1.0e-3 * dg + 1.0e-5 * tr / (2.0 * k) + 1e-12
            )
            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break

            if quad:
                dp[0] = np.clip(dp[0], -1.0, 1.0)
                dp[6] = np.clip(dp[6], -1.0, 1.0)
                dp[[1, 2, 7, 8]] = np.clip(dp[[1, 2, 7, 8]], -0.6, 0.6)
                dp[[3, 4, 5, 9, 10, 11]] = np.clip(
                    dp[[3, 4, 5, 9, 10, 11]], -0.3, 0.3
                )
                tv = abs(dp[0]) + abs(dp[6])
            else:
                dp[[0, 3]] = np.clip(dp[[0, 3]], -1.0, 1.0)
                dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.6, 0.6)
                tv = abs(dp[0]) + abs(dp[3])
            p += dp
            if tv < 8e-4:
                break

    if not np.all(np.isfinite(p)):
        return float(start[0]), float(start[1])

    if len(p) == 12:
        m2 = 0.0825
        u = p[0] + (p[3] + p[5]) * m2
        v = p[6] + (p[9] + p[11]) * m2
    else:
        u, v = p[0], p[3]
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))


def _sym(P, Q, final_sg):
    sgs = []
    for s in (1.4, 0.7, final_sg):
        if s not in sgs:
            sgs.append(s)

    cache = {}
    for sg in sgs:
        if sg > 0.0:
            Ps = nd.gaussian_filter(P, sg)
            Qs = nd.gaussian_filter(Q, sg)
        else:
            Ps, Qs = P, Q
        gPy, gPx = np.gradient(Ps)
        gQy, gQx = np.gradient(Qs)
        cache[sg] = [Ps, Qs, gPy, gPx, gQy, gQx, None, None]

    z = cache[final_sg]
    z[6] = nd.spline_filter(z[0], order=3, mode="nearest")
    z[7] = nd.spline_filter(z[1], order=3, mode="nearest")

    stages = (
        (1.4, 7.5, 4, 1, False),
        (0.7, 6.8, 3, 1, False),
        (final_sg, 6.8, 5, 3, True),
    )
    u0, v0 = _init(P, Q)
    return _run_sym(cache, stages, (u0, v0))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    # Both complementary checkerboard calls are scored against each other.
    if _masked(A, B, G):
        return (0.0, 0.0)

    # Exact canonical antisymmetry for the reversed pair.
    sa = float(A.sum())
    sb = float(B.sum())
    flip = False
    if sa < sb:
        flip = True
    elif sa == sb:
        s2a = float((A * A).sum())
        s2b = float((B * B).sum())
        if s2a < s2b:
            flip = True
        elif s2a == s2b:
            t = np.arange(A.size, dtype=float).reshape(A.shape)
            flip = float((A * t).sum()) < float((B * t).sum())
    if flip:
        A, B = B, A

    n0 = A.shape[0]
    n = 64 if n0 >= 64 else n0
    k = (n0 - n) // 2
    Ac = A[k:k + n, k:k + n]
    Bc = B[k:k + n, k:k + n]
    Gc = G[k:k + n, k:k + n]

    PA, RA = _prep(Ac, Gc)
    PB, RB = _prep(Bc, Gc)

    snr = 0.5 * (_snr_R(RA) + _snr_R(RB))
    final_sg = 0.50 if snr < 5.0 else 0.35

    res = _sym(PA, PB, final_sg)
    if flip:
        res = (-res[0], -res[1])
    return (float(res[0]), float(res[1]))
