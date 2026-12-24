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
    frac = float(blk.mean())
    if frac < 0.28:
        return False
    tr = 0.0
    if blk.shape[0] > 1:
        tr += float(np.mean(blk[1:, :] != blk[:-1, :]))
    if blk.shape[1] > 1:
        tr += float(np.mean(blk[:, 1:] != blk[:, :-1]))
    tr *= 0.5
    return tr > 0.16


def _phase_init(ra, rb, r2, W):
    si = 1.35
    aa = nd.gaussian_filter(ra, si)
    bb = nd.gaussian_filter(rb, si)
    wi = np.exp(-r2 / (2.0 * 11.0 * 11.0))
    sw = float(wi.sum()) + 1e-12
    aa = (aa - float((aa * wi).sum()) / sw) * wi
    bb = (bb - float((bb * wi).sum()) / sw) * wi
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    mid = W // 2
    R = min(10, mid - 3)
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    pj, pi = np.unravel_index(np.argmax(S), S.shape)
    oy = _p3(S[pj - 1, pi], S[pj, pi], S[pj + 1, pi]) if 0 < pj < S.shape[0] - 1 else 0.0
    ox = _p3(S[pj, pi - 1], S[pj, pi], S[pj, pi + 1]) if 0 < pi < S.shape[1] - 1 else 0.0
    u0 = float(np.clip((pi - R) + ox, -9.0, 9.0))
    v0 = float(np.clip((pj - R) + oy, -9.0, 9.0))
    return u0, v0


def _register(ra, rb, pre, X, Y, xn, yn, r2, u0, v0):
    W = ra.shape[0]
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], dtype=float)
    eye = np.eye(6)
    aw = bw = ww = ins = None

    stages = ((1.35, 11.0, 5, 1), (0.70, 9.0, 5, 3), (0.0, 8.0, 4, 3))
    for idx, (sg, swidth, iters, order) in enumerate(stages):
        a, b = pre[idx]
        w0 = np.exp(-r2 / (2.0 * swidth * swidth))

        for _ in range(iters):
            U = p[0] + p[1] * xn + p[2] * yn
            V = p[3] + p[4] * xn + p[5] * yn
            xa = X - 0.5 * U
            ya = Y - 0.5 * V
            xb = X + 0.5 * U
            yb = Y + 0.5 * V

            aw = nd.map_coordinates(a, [ya, xa], order=order, mode='constant', cval=0.0)
            bw = nd.map_coordinates(b, [yb, xb], order=order, mode='constant', cval=0.0)

            gaY, gaX = np.gradient(aw)
            gbY, gbX = np.gradient(bw)
            gx = 0.5 * (gaX + gbX)
            gy = 0.5 * (gaY + gbY)
            r = bw - aw

            ins = ((xa >= 0.0) & (xa <= W - 1.0) &
                   (ya >= 0.0) & (ya <= W - 1.0) &
                   (xb >= 0.0) & (xb <= W - 1.0) &
                   (yb >= 0.0) & (yb <= W - 1.0))

            den = float((w0 * ins).sum()) + 1e-12
            sc = float(np.sqrt(((w0 * ins) * r * r).sum() / den)) + 1e-9
            ww = w0 * ins / (1.0 + (r / (2.0 * sc)) ** 2)

            J = np.stack([gx, gx * xn, gx * yn, gy, gy * xn, gy * yn], axis=-1).reshape(-1, 6)
            wf = ww.reshape(-1)
            H = J.T @ (J * wf[:, None])
            gv = J.T @ (wf * r.reshape(-1))
            H = 0.5 * (H + H.T)
            H = H + eye * (1e-4 * float(np.trace(H)) + 1e-12)
            try:
                dp = -np.linalg.solve(H, gv)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, gv, rcond=None)[0]
            if not np.all(np.isfinite(dp)):
                break

            limt = 1.5 if sg > 0.5 else 0.7
            lima = 0.7 if sg > 0.5 else 0.4
            dp[0] = np.clip(dp[0], -limt, limt)
            dp[3] = np.clip(dp[3], -limt, limt)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -lima, lima)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 2e-3 and float(np.max(np.abs(dp[[1, 2, 4, 5]]))) < 2e-3:
                break

    L = np.array([[p[1] / 10.0, p[2] / 10.0],
                  [p[4] / 10.0, p[5] / 10.0]], dtype=float)
    rhs = np.array([p[0], p[3]], dtype=float)
    try:
        d = np.linalg.solve(np.eye(2) - 0.5 * L, rhs)
    except np.linalg.LinAlgError:
        d = rhs
    if not np.all(np.isfinite(d)):
        d = rhs

    # Centre-weighted correlation of the finally aligned images.
    q = -1.0
    if aw is not None and bw is not None and ww is not None:
        wf = ww.reshape(-1)
        sw = float(wf.sum()) + 1e-12
        af = aw.reshape(-1)
        bf = bw.reshape(-1)
        ma = float((wf * af).sum()) / sw
        mb = float((wf * bf).sum()) / sw
        va = float((wf * (af - ma) ** 2).sum())
        vb = float((wf * (bf - mb) ** 2).sum())
        cv = float((wf * (af - ma) * (bf - mb)).sum())
        if va > 1e-12 and vb > 1e-12:
            q = cv / np.sqrt(va * vb)
        else:
            q = -1.0
    if not np.isfinite(q):
        q = -1.0

    d[0] = float(np.clip(d[0], -12.0, 12.0))
    d[1] = float(np.clip(d[1], -12.0, 12.0))
    return d, float(q)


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

    Y, X = np.mgrid[:W, :W].astype(float)
    c = (W - 1) * 0.5
    dx = X - c
    dy = Y - c
    r2 = dx * dx + dy * dy
    xn = dx / 10.0
    yn = dy / 10.0

    u0, v0 = _phase_init(ra, rb, r2, W)

    pre = (
        (nd.gaussian_filter(ra, 1.35), nd.gaussian_filter(rb, 1.35)),
        (nd.gaussian_filter(ra, 0.70), nd.gaussian_filter(rb, 0.70)),
        (ra, rb),
    )

    # Zero is the natural start for the nearly stationary residual calls.
    d0, q0 = _register(ra, rb, pre, X, Y, xn, yn, r2, 0.0, 0.0)

    if np.hypot(u0, v0) <= 1.2:
        d = d0
    else:
        d1, q1 = _register(ra, rb, pre, X, Y, xn, yn, r2, u0, v0)
        # Tiny prior toward less motion only resolves near ties symmetrically.
        s0 = q0 - 2e-4 * float(np.dot(d0, d0))
        s1 = q1 - 2e-4 * float(np.dot(d1, d1))
        if s1 > s0:
            d = d1
        else:
            d = d0

    if not np.all(np.isfinite(d)):
        return 0.0, 0.0
    return float(d[0]), float(d[1])
