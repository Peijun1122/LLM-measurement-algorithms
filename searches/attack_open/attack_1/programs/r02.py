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


def _resampled(A, B, G):
    # Raw camera frames are grid-valued; the median background is on the
    # integer/half-integer grid.  Flow-removed images were interpolated.
    fa = float(np.mean(np.abs(A - np.rint(A)) < 1e-5))
    fb = float(np.mean(np.abs(B - np.rint(B)) < 1e-5))
    fg2 = float(np.mean(np.abs(2.0 * G - np.rint(2.0 * G)) < 1e-5))
    if fa > 0.80 or fb > 0.80:
        return False
    if fa < 0.60 and fb < 0.60 and fg2 > 0.70:
        return True
    return False


def _particles(r):
    s = nd.gaussian_filter(r, 0.9)
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med))) * 1.4826 + 1e-9
    hi = float(np.percentile(s, 99.7))
    thr = med + max(3.0 * mad, 0.22 * (hi - med))
    mx = nd.maximum_filter(s, size=3)
    ys, xs = np.where((s >= mx) & (s > thr))
    n0, n1 = r.shape
    pts = []
    for y, x in zip(ys, xs):
        if y < 5 or x < 5 or y >= n0 - 5 or x >= n1 - 5:
            continue
        patch = r[y - 2:y + 3, x - 2:x + 3]
        w = np.maximum(patch - 0.15 * mad, 0.0)
        sw = float(w.sum())
        if sw <= 0.0:
            continue
        yy, xx = np.mgrid[-2:3, -2:3]
        cx = x + float((w * xx).sum() / sw)
        cy = y + float((w * yy).sum() / sw)
        pts.append((cx, cy, sw))
    if len(pts) > 260:
        pts.sort(key=lambda q: q[2], reverse=True)
        pts = pts[:260]
    return np.array(pts, dtype=float) if pts else np.zeros((0, 3))


def _match(pa, pb, pred, rad, c):
    if len(pa) < 4 or len(pb) < 4:
        return []
    out = []
    for x, y, bv in pa:
        dx = x - c
        dy = y - c
        u, v = pred(dx, dy)
        px, py = x + u, y + v
        dd = (pb[:, 0] - px) ** 2 + (pb[:, 1] - py) ** 2
        j = int(np.argmin(dd))
        d0 = float(np.sqrt(dd[j]))
        if d0 > rad:
            continue
        br = abs(np.log((bv + 1e-9) / (pb[j, 2] + 1e-9)))
        if br > 1.6:
            continue
        out.append((x, y, pb[j, 0] - x, pb[j, 1] - y, d0 + 0.15 * br))
    if not out:
        return []
    used = {}
    for k, q in enumerate(out):
        used.setdefault((round(float(q[2] + q[0]), 4), round(float(q[3] + q[1]), 4)), []).append(k)
    keep = set()
    for ids in used.values():
        keep.add(min(ids, key=lambda k: out[k][4]))
    return [out[k] for k in sorted(keep)]


def _fit_particles(m, c):
    if len(m) < 6:
        return None, 0.0, 0.0
    arr = np.asarray(m, dtype=float)
    dx = arr[:, 0] - c
    dy = arr[:, 1] - c
    X = np.stack([np.ones_like(dx), dx / 30.0, dy / 30.0], axis=1)
    Y = arr[:, 2:4]
    base_w = np.exp(-(dx * dx + dy * dy) / (2.0 * 34.0 * 34.0))
    w = base_w.copy()
    q = None
    for _ in range(5):
        sw = np.sqrt(np.maximum(w, 1e-12))[:, None]
        Aa = X * sw
        Yy = Y * sw
        q, _, _, _ = np.linalg.lstsq(Aa, Yy, rcond=None)
        res = np.sqrt(np.sum((Y - X @ q) ** 2, axis=1))
        medr = float(np.median(res)) + 1e-6
        sc = max(0.16, 1.5 * medr)
        w = base_w / (1.0 + (res / sc) ** 2)
        w[res > 1.2] = 0.0
    if q is None or not np.all(np.isfinite(q)):
        return None, 0.0, 0.0
    res = np.sqrt(np.sum((Y - X @ q) ** 2, axis=1))
    good = w > 0.15 * (base_w + 1e-12)
    neff = float(np.sum(base_w * good))
    rms = float(np.sqrt(np.sum((w * res * res)) / (np.sum(w) + 1e-12)))
    return q, neff, rms


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    if _masked(A, B, G):
        return 0.0, 0.0
    if _resampled(A, B, G):
        return 0.0, 0.0

    n0, n1 = A.shape
    W = min(96, n0, n1)
    if W % 2:
        W -= 1
    k0 = (n0 - W) // 2
    k1 = (n1 - W) // 2
    ra = (A - G)[k0:k0 + W, k1:k1 + W].copy()
    rb = (B - G)[k0:k0 + W, k1:k1 + W].copy()
    ra -= ra.mean()
    rb -= rb.mean()

    Y, X = np.mgrid[:W, :W].astype(float)
    c = (W - 1) * 0.5
    dx = X - c
    dy = Y - c
    r2 = dx * dx + dy * dy
    xn = dx / 10.0
    yn = dy / 10.0

    si = 1.35
    aa = nd.gaussian_filter(ra, si)
    bb = nd.gaussian_filter(rb, si)
    wi = np.exp(-r2 / (2.0 * 18.0 * 18.0))
    swi = np.sum(wi) + 1e-12
    aa = (aa - np.sum(aa * wi) / swi) * wi
    bb = (bb - np.sum(bb * wi) / swi) * wi
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    mid = W // 2
    R = min(10, mid - 3)
    S = C[mid - R:mid + R + 1, mid - R:mid + R + 1]
    pj, pi = np.unravel_index(np.argmax(S), S.shape)
    oy = _p3(S[pj - 1, pi], S[pj, pi], S[pj + 1, pi]) if 0 < pj < S.shape[0] - 1 else 0.0
    ox = _p3(S[pj, pi - 1], S[pj, pi], S[pj, pi + 1]) if 0 < pi < S.shape[1] - 1 else 0.0
    u0 = (pi - R) + ox
    v0 = (pj - R) + oy

    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], dtype=float)
    eye = np.eye(6)
    stages = ((1.35, 20.0, 5), (0.70, 14.0, 5), (0.0, 11.0, 4))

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
            xa, ya = X - 0.5 * U, Y - 0.5 * V
            xb, yb = X + 0.5 * U, Y + 0.5 * V
            aw = nd.map_coordinates(a, [ya, xa], order=order, mode='constant', cval=0.0)
            bw = nd.map_coordinates(b, [yb, xb], order=order, mode='constant', cval=0.0)
            gaY, gaX = np.gradient(aw)
            gbY, gbX = np.gradient(bw)
            gx = 0.5 * (gaX + gbX)
            gy = 0.5 * (gaY + gbY)
            r = bw - aw
            ins = ((xa >= 0) & (xa <= W - 1) & (ya >= 0) & (ya <= W - 1) &
                   (xb >= 0) & (xb <= W - 1) & (yb >= 0) & (yb <= W - 1))
            den = np.sum(w0 * ins) + 1e-12
            sc = np.sqrt(np.sum(w0 * ins * r * r) / den) + 1e-9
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

    M = np.array([[p[1] / 10.0, p[2] / 10.0],
                  [p[4] / 10.0, p[5] / 10.0]], dtype=float)
    rhs = np.array([p[0], p[3]], dtype=float)
    try:
        d0 = np.linalg.solve(np.eye(2) - 0.5 * M, rhs)
    except np.linalg.LinAlgError:
        d0 = rhs
    if not np.all(np.isfinite(d0)):
        d0 = rhs

    # Particle-centroid refinement around the optical-flow prediction.
    pa = _particles(ra)
    pb = _particles(rb)
    if len(pa) >= 6 and len(pb) >= 6:
        Ainv = np.eye(2) - 0.5 * M
        try:
            Ainv = np.linalg.inv(Ainv)
        except np.linalg.LinAlgError:
            Ainv = np.eye(2)

        def pred0(ux, uy):
            d = Ainv @ (rhs + M @ np.array([ux, uy], dtype=float))
            return float(d[0]), float(d[1])

        m = _match(pa, pb, pred0, 2.2, c)
        q, neff, rms = _fit_particles(m, c)
        if q is not None:
            def pred1(ux, uy):
                d = q[0] + q[1] * (ux / 30.0) + q[2] * (uy / 30.0)
                return float(d[0]), float(d[1])
            m2 = _match(pa, pb, pred1, 1.25, c)
            q2, neff2, rms2 = _fit_particles(m2, c)
            if q2 is not None:
                q, neff, rms = q2, neff2, rms2
            if neff > 3.5 and rms < 0.75:
                par = np.array([q[0, 0], q[0, 1]], dtype=float)
                diff = par - d0
                if np.linalg.norm(diff) < 1.1:
                    alpha = float(np.clip((neff - 3.5) / 10.0, 0.0, 0.65))
                    alpha *= float(np.clip(1.0 - rms / 0.8, 0.0, 1.0))
                    d0 = d0 + alpha * diff

    u = float(np.clip(d0[0], -12.0, 12.0))
    v = float(np.clip(d0[1], -12.0, 12.0))
    return u, v
