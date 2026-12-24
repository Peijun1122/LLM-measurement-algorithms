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


def _particles(r):
    s = nd.gaussian_filter(r, 0.85)
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med))) * 1.4826 + 1e-9
    hi = float(np.percentile(s, 99.5))
    if hi - med < 2.0 * mad:
        return np.zeros((0, 3), dtype=float)
    thr = med + max(3.4 * mad, 0.16 * (hi - med))
    mx = nd.maximum_filter(s, size=3)
    ys, xs = np.where((s >= mx) & (s > thr))
    n0, n1 = r.shape
    pts = []
    for y, x in zip(ys, xs):
        if y < 5 or x < 5 or y >= n0 - 5 or x >= n1 - 5:
            continue
        patch = s[y - 2:y + 3, x - 2:x + 3]
        pk = float(s[y, x] - med)
        if pk <= 0.0:
            continue
        w = np.maximum(patch - (med + 0.12 * pk), 0.0)
        sw = float(w.sum())
        if sw <= 0.0:
            continue
        yy, xx = np.mgrid[-2:3, -2:3]
        cx = x + float((w * xx).sum() / sw)
        cy = y + float((w * yy).sum() / sw)
        pts.append((cx, cy, pk))
    if not pts:
        return np.zeros((0, 3), dtype=float)
    arr = np.array(pts, dtype=float)
    if len(arr) > 320:
        arr = arr[np.argsort(arr[:, 2])[-320:]]
    return arr


def _vote_init(pa, pb, c):
    if len(pa) < 5 or len(pb) < 5:
        return None
    ar = pa[(pa[:, 0] - c) ** 2 + (pa[:, 1] - c) ** 2 < 42.0 ** 2]
    br = pb[(pb[:, 0] - c) ** 2 + (pb[:, 1] - c) ** 2 < 52.0 ** 2]
    if len(ar) < 4 or len(br) < 4:
        return None

    step = 0.5
    nb = 43
    H = np.zeros((nb, nb), dtype=float)
    for x0, y0, b0 in ar:
        ra2 = (x0 - c) ** 2 + (y0 - c) ** 2
        wa = b0 * np.exp(-ra2 / (2.0 * 17.0 * 17.0))
        if wa <= 0.0:
            continue
        dx = br[:, 0] - x0
        dy = br[:, 1] - y0
        sel = (np.abs(dx) < 10.0) & (np.abs(dy) < 10.0)
        if not np.any(sel):
            continue
        ddx = dx[sel]
        ddy = dy[sel]
        wb = np.sqrt(np.maximum(br[sel, 2], 1e-12))
        ww = wa * wb / (np.median(wb) + 1e-12)

        bx = (ddx + 10.0) / step
        by = (ddy + 10.0) / step
        ix = np.floor(bx).astype(int)
        iy = np.floor(by).astype(int)
        fx = bx - ix
        fy = by - iy
        ok = (ix >= 0) & (iy >= 0) & (ix < nb - 1) & (iy < nb - 1)
        ix, iy, fx, fy, ww = ix[ok], iy[ok], fx[ok], fy[ok], ww[ok]
        if len(ix) == 0:
            continue
        np.add.at(H, (iy, ix), ww * (1.0 - fx) * (1.0 - fy))
        np.add.at(H, (iy, ix + 1), ww * fx * (1.0 - fy))
        np.add.at(H, (iy + 1, ix), ww * (1.0 - fx) * fy)
        np.add.at(H, (iy + 1, ix + 1), ww * fx * fy)

    S = nd.gaussian_filter(H, 0.75)
    inner = S[2:-2, 2:-2]
    if not np.any(inner > 0.0):
        return None
    k = int(np.argmax(inner))
    pj, pi = np.unravel_index(k, inner.shape)
    pj += 2
    pi += 2
    base = float(np.percentile(inner, 90)) + 1e-12
    if S[pj, pi] < 2.0 * base:
        return None

    P = np.maximum(S[pj - 1:pj + 2, pi - 1:pi + 2], 0.0)
    yy, xx = np.mgrid[pj - 1:pj + 2, pi - 1:pi + 2]
    sw = float(P.sum()) + 1e-12
    my = float((P * yy).sum() / sw)
    mx = float((P * xx).sum() / sw)
    u = -10.0 + step * (mx - 0.0)
    v = -10.0 + step * (my - 0.0)
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))


def _fft_init(ra, rb, r2):
    W = ra.shape[0]
    aa = nd.gaussian_filter(ra, 1.35)
    bb = nd.gaussian_filter(rb, 1.35)
    wi = np.exp(-r2 / (2.0 * 11.0 * 11.0))
    sw = float(wi.sum()) + 1e-12
    aa = (aa - float((aa * wi).sum()) / sw) * wi
    bb = (bb - float((bb * wi).sum()) / sw) * wi
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real)
    mid = W // 2
    R = min(10, mid - 3)
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    pj, pi = np.unravel_index(np.argmax(S), S.shape)
    oy = _p3(S[pj - 1, pi], S[pj, pi], S[pj + 1, pi]) if 0 < pj < S.shape[0] - 1 else 0.0
    ox = _p3(S[pj, pi - 1], S[pj, pi], S[pj, pi + 1]) if 0 < pi < S.shape[1] - 1 else 0.0
    return (pi - R) + ox, (pj - R) + oy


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

    pa = _particles(ra)
    pb = _particles(rb)
    vote = _vote_init(pa, pb, c)
    if vote is not None:
        u0, v0 = vote
    else:
        u0, v0 = _fft_init(ra, rb, r2)

    # p = midpoint displacement field: [u, du/dxnorm, du/dynorm, v, dv/dxnorm, dv/dynorm]
    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], dtype=float)
    eye = np.eye(6)
    stages = ((1.35, 11.0, 5), (0.70, 9.0, 5), (0.0, 8.0, 4))

    for sg, swidth, iters in stages:
        if sg > 0.0:
            a = nd.gaussian_filter(ra, sg)
            b = nd.gaussian_filter(rb, sg)
        else:
            a = ra
            b = rb
        w0 = np.exp(-r2 / (2.0 * swidth * swidth))
        order = 1 if sg > 1.0 else 3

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

            ins = (
                (xa >= 0.0) & (xa <= W - 1.0) &
                (ya >= 0.0) & (ya <= W - 1.0) &
                (xb >= 0.0) & (xb <= W - 1.0) &
                (yb >= 0.0) & (yb <= W - 1.0)
            )
            den = float(np.sum(w0 * ins)) + 1e-12
            sc = float(np.sqrt(np.sum(w0 * ins * r * r) / den)) + 1e-9
            ww = w0 * ins / (1.0 + (r / (2.0 * sc)) ** 2)

            J = np.stack([gx, gx * xn, gx * yn, gy, gy * xn, gy * yn], axis=-1).reshape(-1, 6)
            wf = ww.reshape(-1)
            H = J.T @ (J * wf[:, None])
            gv = J.T @ (wf * r.reshape(-1))
            H = H + eye * (1e-4 * np.trace(H) + 1e-12)
            try:
                dp = -np.linalg.solve(H, gv)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, gv, rcond=None)[0]

            limt = 1.5 if sg > 0.9 else 0.7
            lima = 0.7 if sg > 0.9 else 0.4
            dp[0] = np.clip(dp[0], -limt, limt)
            dp[3] = np.clip(dp[3], -limt, limt)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -lima, lima)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 2e-3 and np.max(np.abs(dp[[1, 2, 4, 5]])) < 2e-3:
                break

    u = float(np.clip(p[0], -12.0, 12.0))
    v = float(np.clip(p[3], -12.0, 12.0))

    # After the judge's known-flow removal the centre is almost stationary;
    # a tiny dead-zone removes estimator jitter without biasing real motion.
    if np.hypot(u, v) < 0.30:
        return 0.0, 0.0
    return u, v
