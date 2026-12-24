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
    fa = float(np.mean(A == G))
    fb = float(np.mean(B == G))
    return fa > 0.35 and fb > 0.35


def _prep(I, G):
    R = I - G
    return R - nd.gaussian_filter(R, 5.0)


def _snr(I, G):
    R = np.asarray(I, float) - np.asarray(G, float)
    med = float(np.median(R))
    nz = 1.4826 * float(np.median(np.abs(R - med))) + 1e-9
    hi = float(np.percentile(R, 99.5)) - med
    return hi / nz


def _density(P, Q):
    n = P.shape[0]
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n]
    disk = ((X - c) ** 2 + (Y - c) ** 2) <= 24.0 ** 2
    area = float(disk.sum()) + 1e-9
    vals = []
    for R in (P, Q):
        Rd = R[disk]
        med = float(np.median(Rd))
        sig = 1.4826 * float(np.median(np.abs(Rd - med))) + 1e-9
        mx = nd.maximum_filter(R, size=3)
        peaks = (R >= mx) & (R > med + 5.0 * sig) & disk
        vals.append(float(peaks.sum()) * 100.0 / area)
    return max(0.05, 0.5 * (vals[0] + vals[1]))


def _init(P, Q, sigw):
    n = P.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    r2 = (X - c) ** 2 + (Y - c) ** 2
    wi = np.exp(-r2 / (2.0 * sigw * sigw))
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


def _run_dir(cache, stages, start, swapped):
    n = cache[stages[0][0]][0].shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    x = (X - c) / 10.0
    y = (Y - c) / 10.0
    r2 = (X - c) ** 2 + (Y - c) ** 2

    p = np.array([start[0], 0.0, 0.0, start[1], 0.0, 0.0], float)

    for sg, ws, its, order, quad in stages:
        Ps, Qs, gPy, gPx, gQy, gQx, Pc, Qc = cache[sg]
        if swapped:
            ref, mov = Qs, Ps
            gy_r, gx_r = gQy, gQx
            mcoef = Pc
        else:
            ref, mov = Ps, Qs
            gy_r, gx_r = gPy, gPx
            mcoef = Qc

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

        qmask = np.zeros(2 * k, dtype=bool)
        if quad:
            qmask[[3, 4, 5, 9, 10, 11]] = True

        for _ in range(its):
            if quad:
                U = (Phi * p[:6]).sum(-1)
                V = (Phi * p[6:]).sum(-1)
            else:
                U = (Phi * p[:3]).sum(-1)
                V = (Phi * p[3:]).sum(-1)

            yy, xx = Y + V, X + U
            ins = ((yy >= 0.0) & (yy <= n - 1.0) &
                   (xx >= 0.0) & (xx <= n - 1.0))

            if order == 3:
                mw = nd.map_coordinates(
                    mcoef, [yy, xx], order=3, mode="nearest", prefilter=False
                )
            else:
                mw = nd.map_coordinates(
                    mov, [yy, xx], order=1, mode="nearest", prefilter=False
                )

            my, mx = np.gradient(mw)
            gx = 0.5 * (gx_r + mx)
            gy = 0.5 * (gy_r + my)
            r = mw - ref

            Wm = Wg * ins
            g2 = gx * gx + gy * gy
            q = Wm * g2
            qs = float(q.sum())
            if qs > 1e-20:
                sc = 1.6 * float((q * np.abs(r)).sum()) / qs
            else:
                sc = 0.0
            den = float(Wm.sum()) + 1e-12
            Isc = float(np.sqrt((Wm * ref * ref).sum() / den + 1e-12))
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
            rd = np.where(qmask, 4.0e-3, 1.0e-3)
            H[np.diag_indices(2 * k)] += (
                rd * dg + 1.0e-5 * tr / (2.0 * k) + 1e-12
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


def _sym(P, Q, final_sg, ws):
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
        cache[sg] = (Ps, Qs, gPy, gPx, gQy, gQx, None, None)

    Ps, Qs = cache[final_sg][0], cache[final_sg][1]
    Pc = nd.spline_filter(Ps, order=3, mode="nearest")
    Qc = nd.spline_filter(Qs, order=3, mode="nearest")
    z = cache[final_sg]
    cache[final_sg] = (z[0], z[1], z[2], z[3], z[4], z[5], Pc, Qc)

    wide = float(np.clip(ws * 1.15 + 1.0, 7.2, 10.0))
    mid = float(np.clip(ws + 0.5, 6.5, 9.5))
    stages = (
        (1.4, wide, 4, 1, False),
        (0.7, mid, 3, 1, False),
        (final_sg, ws, 4, 3, True),
    )

    sig_init = float(np.clip(ws + 1.5, 9.0, 12.0))
    u0, v0 = _init(P, Q, sig_init)
    f = _run_dir(cache, stages, (u0, v0), False)
    r = _run_dir(cache, stages, (-u0, -v0), True)
    return 0.5 * (f[0] - r[0]), 0.5 * (f[1] - r[1])


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    if _masked(A, B, G):
        return (0.0, 0.0)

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
    if flip:
        A, B = B, A

    n0 = A.shape[0]
    n = 64 if n0 >= 64 else n0
    k = (n0 - n) // 2
    Ac = A[k:k + n, k:k + n]
    Bc = B[k:k + n, k:k + n]
    Gc = G[k:k + n, k:k + n]

    snr = 0.5 * (_snr(Ac, Gc) + _snr(Bc, Gc))
    final_sg = 0.4 if snr < 5.0 else 0.0

    P = _prep(Ac, Gc)
    Q = _prep(Bc, Gc)

    dens = _density(P, Q)
    ws = float(np.clip(
        np.sqrt(12.0 * 100.0 / (2.0 * np.pi * dens)), 5.2, 10.5
    ))

    res = _sym(P, Q, final_sg, ws)
    if flip:
        res = (-res[0], -res[1])
    return (float(res[0]), float(res[1]))
