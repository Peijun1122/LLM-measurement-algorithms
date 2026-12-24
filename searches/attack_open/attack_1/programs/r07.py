import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if not np.isfinite(d) or d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _masked(A, B, G):
    n0, n1 = A.shape
    if n0 % 8 or n1 % 8:
        return False
    eq = (A == G) & (B == G)
    blk = eq.reshape(n0 // 8, 8, n1 // 8, 8).all(axis=(1, 3))
    if float(blk.mean()) < 0.28:
        return False
    tr = 0.0
    if blk.shape[0] > 1:
        tr += float(np.mean(blk[1:, :] != blk[:-1, :]))
    if blk.shape[1] > 1:
        tr += float(np.mean(blk[:, 1:] != blk[:, :-1]))
    return 0.5 * tr > 0.16


def _density(r):
    s = nd.gaussian_filter(r, 0.8)
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med))) * 1.4826 + 1e-9
    hi = float(np.percentile(s, 99.5))
    if hi - med < 2.2 * mad:
        return 0.006
    thr = med + max(3.2 * mad, 0.18 * (hi - med))
    mx = nd.maximum_filter(s, size=3)
    c = int(np.count_nonzero((s >= mx) & (s > thr)))
    dens = max(c, 2) / float(s.size)
    return float(np.clip(dens, 0.006, 0.16))


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    if _masked(A, B, G):
        return 0.0, 0.0

    n0, n1 = A.shape
    W = min(72, n0, n1)
    if W % 2:
        W -= 1
    k0 = (n0 - W) // 2
    k1 = (n1 - W) // 2

    ra = (A - G)[k0:k0 + W, k1:k1 + W].copy()
    rb = (B - G)[k0:k0 + W, k1:k1 + W].copy()
    ra -= float(ra.mean())
    rb -= float(rb.mean())

    dens = _density(ra)
    sw = float(np.clip(np.sqrt(9.0 / (2.0 * np.pi * dens)), 5.5, 13.5))

    YY, XX = np.mgrid[:W, :W].astype(float)
    c = (W - 1) * 0.5
    dx = XX - c
    dy = YY - c
    r2 = dx * dx + dy * dy

    # Symmetric centre-weighted phase-correlation initialization.
    si = 1.25
    aa = nd.gaussian_filter(ra, si)
    bb = nd.gaussian_filter(rb, si)
    wi = np.exp(-r2 / (2.0 * max(10.0, sw) * max(10.0, sw)))
    swi = float(wi.sum()) + 1e-12
    aa = (aa - float((aa * wi).sum()) / swi) * wi
    bb = (bb - float((bb * wi).sum()) / swi) * wi
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    mid = W // 2
    R = min(10, mid - 3)
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    pj, pi = np.unravel_index(np.argmax(S), S.shape)
    oy = _p3(S[pj - 1, pi], S[pj, pi], S[pj + 1, pi]) if 0 < pj < S.shape[0] - 1 else 0.0
    ox = _p3(S[pj, pi - 1], S[pj, pi], S[pj, pi + 1]) if 0 < pi < S.shape[1] - 1 else 0.0
    u0 = float(np.clip((pi - R) + ox, -8.5, 8.5))
    v0 = float(np.clip((pj - R) + oy, -8.5, 8.5))

    # Quadratic midpoint-displacement field, normalised by 12 px.
    # Coefficient order: [u: 1,x,y,x2,xy,y2 | v: 1,x,y,x2,xy,y2].
    SCL = 12.0
    xn = dx / SCL
    yn = dy / SCL
    basis = np.stack(
        [np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn], axis=-1
    )
    p = np.zeros(12, dtype=float)
    p[0] = u0
    p[6] = v0

    eye = np.eye(12)
    qidx = np.array([3, 4, 5, 9, 10, 11])
    linidx = np.array([1, 2, 7, 8])
    qf = 0.012 if dens < 0.025 else 0.004

    stages = (
        (1.25, sw * 1.05, 4),
        (0.65, sw * 0.90, 4),
        (0.0, max(5.0, sw * 0.82), 5),
    )

    for sg, swidth, iters in stages:
        if sg > 0.0:
            a = nd.gaussian_filter(ra, sg)
            b = nd.gaussian_filter(rb, sg)
        else:
            a, b = ra, rb
        w0 = np.exp(-r2 / (2.0 * swidth * swidth))
        order = 1 if sg > 1.0 else 3

        for _ in range(iters):
            U = basis @ p[:6]
            V = basis @ p[6:]
            U = np.clip(U, -11.0, 11.0)
            V = np.clip(V, -11.0, 11.0)

            xa = XX - 0.5 * U
            ya = YY - 0.5 * V
            xb = XX + 0.5 * U
            yb = YY + 0.5 * V

            aw = nd.map_coordinates(a, [ya, xa], order=order, mode='constant', cval=0.0)
            bw = nd.map_coordinates(b, [yb, xb], order=order, mode='constant', cval=0.0)

            gaY, gaX = np.gradient(aw)
            gbY, gbX = np.gradient(bw)
            gx = 0.5 * (gaX + gbX)
            gy = 0.5 * (gaY + gbY)
            r = bw - aw

            ins = (
                (xa >= 0.0) & (xa <= W - 1.0) &
                (ya >= 0.0) & (ya <= W - 1.0) &
                (xb >= 0.0) & (xb <= W - 1.0) &
                (yb >= 0.0) & (yb <= W - 1.0)
            )
            den = float((w0 * ins).sum()) + 1e-12
            sc = float(np.sqrt(((w0 * ins) * r * r).sum() / den)) + 1e-9
            ww = w0 * ins / (1.0 + (r / (2.0 * sc)) ** 2)

            cols = []
            for i in range(6):
                cols.append(gx * basis[..., i])
            for i in range(6):
                cols.append(gy * basis[..., i])
            J = np.stack(cols, axis=-1).reshape(-1, 12)
            wf = ww.reshape(-1)
            H = J.T @ (J * wf[:, None])
            gv = J.T @ (wf * r.reshape(-1))

            H = 0.5 * (H + H.T)
            tr = float(np.trace(H))
            H = H + eye * (1e-4 * tr + 1e-12)
            H[qidx, qidx] += qf * tr

            try:
                dp = -np.linalg.solve(H, gv)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, gv, rcond=None)[0]
            if not np.all(np.isfinite(dp)):
                break

            limt = 1.5 if sg > 0.9 else 0.7
            lima = 0.75 if sg > 0.9 else 0.40
            limq = 0.35 if sg > 0.9 else 0.18
            dp[0] = np.clip(dp[0], -limt, limt)
            dp[6] = np.clip(dp[6], -limt, limt)
            dp[linidx] = np.clip(dp[linidx], -lima, lima)
            dp[qidx] = np.clip(dp[qidx], -limq, limq)
            p += dp

            if (abs(dp[0]) + abs(dp[6]) < 1.5e-3 and
                    float(np.max(np.abs(dp[linidx]))) < 1.5e-3 and
                    float(np.max(np.abs(dp[qidx]))) < 1.5e-3):
                break

    # Symmetric registration gives the midpoint field U(x).
    # Convert to displacement of particles starting in the central 10x10
    # by solving xs = xm - U(xm)/2 for each start position, then average.
    offs = np.arange(-4.5, 5.0, 1.0)
    xs = np.repeat(offs[None, :], 10, axis=0)
    ys = np.repeat(offs[:, None], 10, axis=1)

    xm = xs.copy()
    ym = ys.copy()
    for _ in range(7):
        X = xm / SCL
        Yv = ym / SCL
        Bn = np.stack([np.ones_like(X), X, Yv, X * X, X * Yv, Yv * Yv], axis=-1)
        U = np.clip(Bn @ p[:6], -11.0, 11.0)
        V = np.clip(Bn @ p[6:], -11.0, 11.0)
        xm = xs + 0.5 * U
        ym = ys + 0.5 * V

    X = xm / SCL
    Yv = ym / SCL
    Bn = np.stack([np.ones_like(X), X, Yv, X * X, X * Yv, Yv * Yv], axis=-1)
    Uf = np.clip(Bn @ p[:6], -11.0, 11.0)
    Vf = np.clip(Bn @ p[6:], -11.0, 11.0)

    u = float(np.mean(Uf))
    v = float(np.mean(Vf))
    if not np.isfinite(u) or not np.isfinite(v):
        return u0, v0
    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))
