import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(I, G):
    z = np.asarray(I, float) - np.asarray(G, float)
    z = z - nd.gaussian_filter(z, 4.0, mode='nearest')
    neg = z[z < 0.0]
    if neg.size > 200:
        sig = -np.median(neg) / 0.67448975
    else:
        sig = 1.4826 * np.median(np.abs(z - np.median(z)))
    return z, max(float(sig), 1e-6)


def _coarse(pa, pb):
    n = pa.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    rr = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    c = n // 2
    R = 10
    FB = np.fft.fft2(pb - np.mean(pb))
    cand = [(0.0, 0.0)]

    for s in (10.0, 18.0, 32.0, 48.0):
        w = np.exp(-rr / (2.0 * s * s))
        ma = np.sum(w * pa) / (np.sum(w) + 1e-12)
        C = np.fft.fftshift(
            np.fft.ifft2(np.conj(np.fft.fft2((pa - ma) * w)) * FB).real
        )
        sub = C[c - R:c + R + 1, c - R:c + R + 1]
        iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
        py, px = c - R + iy, c - R + ix
        dx, dy = float(ix - R), float(iy - R)
        if 0 < px < n - 1:
            dx += _p3(C[py, px - 1], C[py, px], C[py, px + 1])
        if 0 < py < n - 1:
            dy += _p3(C[py - 1, px], C[py, px], C[py + 1, px])
        if np.isfinite(dx) and np.isfinite(dy):
            cand.append((dx, dy))

    wcache = []
    for s in (8.0, 14.0):
        w = np.exp(-rr / (2.0 * s * s))
        wcache.append((w, np.sum(w) + 1e-12))

    best = (0.0, 0.0)
    best_score = -1e12
    for u, v in cand:
        if abs(u) > 10.5 or abs(v) > 10.5:
            continue
        bs = nd.map_coordinates(pb, [Y + v, X + u], order=1,
                                mode='nearest')
        sc = 0.0
        for w, sw in wcache:
            da = pa - np.sum(w * pa) / sw
            db = bs - np.sum(w * bs) / sw
            cov = np.sum(w * da * db)
            va = np.sum(w * da * da)
            vb = np.sum(w * db * db)
            if va > 1e-12 and vb > 1e-12:
                sc += cov / np.sqrt(va * vb)
        if np.isfinite(sc) and sc > best_score:
            best_score = sc
            best = (u, v)
    return best


def _peaks(z):
    s = nd.gaussian_filter(z, 0.60, mode='nearest')
    neg = s[s < 0.0]
    if neg.size > 200:
        sig = -np.median(neg) / 0.67448975
    else:
        sig = 1.4826 * np.median(np.abs(s - np.median(s)))
    sig = max(float(sig), 1e-6)

    def find(thr):
        mx = nd.maximum_filter(s, size=3, mode='nearest')
        ys, xs = np.where((s >= mx) & (s > thr))
        ok = ((ys >= 3) & (ys <= 124) &
              (xs >= 3) & (xs <= 124))
        return ys[ok], xs[ok]

    ys, xs = find(1.7 * sig)
    if len(xs) < 35:
        ys, xs = find(1.25 * sig)
    if len(xs) < 8:
        ys, xs = find(0.9 * sig)
    if len(xs) == 0:
        return np.zeros((0, 3), float)

    m = s[ys, xs]
    l = s[ys, xs - 1]
    r = s[ys, xs + 1]
    u = s[ys, xs - 1]
    d = s[ys, xs + 1]
    dn = s[ys - 1, xs]
    up = s[ys + 1, xs]

    dx = np.zeros(len(xs), float)
    dy = np.zeros(len(xs), float)

    denx = l - 2.0 * m + r
    okx = denx < -1e-9
    dx[okx] = 0.5 * (l[okx] - r[okx]) / denx[okx]

    deny = dn - 2.0 * m + up
    oky = deny < -1e-9
    dy[oky] = 0.5 * (dn[oky] - up[oky]) / deny[oky]

    dx = np.clip(dx, -0.65, 0.65)
    dy = np.clip(dy, -0.65, 0.65)

    pts = np.empty((len(xs), 3), float)
    pts[:, 0] = xs + dx
    pts[:, 1] = ys + dy
    pts[:, 2] = m
    return pts


def _basis(Axy, L):
    x = (Axy[:, 0] - 63.5) / L
    y = (Axy[:, 1] - 63.5) / L
    one = np.ones_like(x)
    return np.stack([one, x, y, x * x, x * y, y * y], axis=1)


def _em_fit(C, Axy, Bxy, bmall, mask, sigma, sigw, ridge, order, iters):
    if int(np.sum(mask)) < 4 or len(Bxy) < 2:
        return C
    X = Axy[mask]
    Bm = bmall[mask]
    r2 = (X[:, 0] - 63.5) ** 2 + (X[:, 1] - 63.5) ** 2
    ctr = np.exp(-r2 / (2.0 * sigw * sigw))
    k = 3 if order == 3 else 6

    rhoB = max(len(Bxy) / 16384.0, 1e-5)
    c0 = max(0.12, 2.2 * rhoB * 2.0 * np.pi * sigma * sigma)

    for _ in range(iters):
        pred = Bm[:, :k] @ C[:, :k].T
        px = X[:, 0] + pred[:, 0]
        py = X[:, 1] + pred[:, 1]

        dx = Bxy[:, 0][None, :] - px[:, None]
        dy = Bxy[:, 1][None, :] - py[:, None]
        d2 = dx * dx + dy * dy
        K = np.exp(-0.5 * d2 / (sigma * sigma))

        rowK = np.sum(K, axis=1)
        P = K / (rowK[:, None] + c0)
        rs = np.sum(P, axis=1)
        meanB = (P @ Bxy) / np.maximum(rs[:, None], 1e-9)
        target = meanB - X
        target[rs < 1e-7] = pred[rs < 1e-7]

        conc = np.sum(P * P, axis=1) / (rs * rs + 1e-12)
        conc = np.clip(conc, 0.0, 1.0)

        res = np.sqrt(np.sum((target - pred) ** 2, axis=1))
        sc = max(2.0 * sigma, 0.45)
        rw = 1.0 / (1.0 + (res / sc) ** 2)
        w = ctr * rs * (0.30 + 0.70 * conc) * rw
        w[rs < 1e-7] = 0.0

        if float(np.sum(w)) < 1e-7:
            continue

        Bk = Bm[:, :k]
        H = Bk.T @ (Bk * w[:, None])
        rhs = Bk.T @ (w[:, None] * target)
        tr = float(np.trace(H)) + 1e-12
        H += np.eye(k) * (1e-6 * tr + 1e-12)
        if k == 6:
            H[3, 3] += ridge * tr
            H[4, 4] += ridge * tr
            H[5, 5] += ridge * tr
            H[1, 1] += 1e-5 * tr
            H[2, 2] += 1e-5 * tr

        try:
            sol = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(sol)):
            break
        Cn = np.zeros_like(C)
        Cn[:, :k] = sol.T
        C = Cn
    return C


def estimate(A, B, G):
    za, sa = _prep(A, G)
    zb, sb = _prep(B, G)

    pa = np.maximum(za - 0.65 * sa, 0.0)
    pb = np.maximum(zb - 0.65 * sb, 0.0)
    sc = np.percentile(np.concatenate([pa.ravel(), pb.ravel()]),
                       99.7) + 1e-9
    pa /= sc
    pb /= sc

    u0, v0 = _coarse(pa, pb)
    PA = _peaks(za)
    PB = _peaks(zb)

    if len(PA) < 4 or len(PB) < 4:
        return float(np.clip(u0, -12, 12)), float(np.clip(v0, -12, 12))

    ra = (PA[:, 0] - 63.5) ** 2 + (PA[:, 1] - 63.5) ** 2
    ka = ra <= 55.0 * 55.0
    n_in = int(np.sum(ka))
    if n_in < 4:
        return float(np.clip(u0, -12, 12)), float(np.clip(v0, -12, 12))

    rho = n_in / (np.pi * 55.0 * 55.0)
    ia = np.where(ka)[0]
    ia = ia[np.argsort(ra[ka])[:200]]
    Axy = PA[ia, :2].copy()

    cxB = 63.5 + u0
    cyB = 63.5 + v0
    rb = (PB[:, 0] - cxB) ** 2 + (PB[:, 1] - cyB) ** 2
    kb = rb <= 68.0 * 68.0
    if int(np.sum(kb)) < 4:
        return float(np.clip(u0, -12, 12)), float(np.clip(v0, -12, 12))
    ib = np.where(kb)[0]
    ib = ib[np.argsort(rb[kb])[:380]]
    Bxy = PB[ib, :2].copy()

    L = 26.0
    bmall = _basis(Axy, L)
    r2a = (Axy[:, 0] - 63.5) ** 2 + (Axy[:, 1] - 63.5) ** 2

    sf = float(np.clip(
        np.sqrt(30.0 / (2.0 * np.pi * max(rho, 0.001))),
        12.0, 34.0
    ))

    C = np.zeros((2, 6), float)
    C[0, 0], C[1, 0] = u0, v0

    stages = (
        (3, 2.00, min(46.0, max(30.0, 1.70 * sf)), 0.0000, 5),
        (3, 1.15, min(38.0, max(22.0, 1.25 * sf)), 0.0000, 5),
        (6, 0.85, max(15.0, 1.10 * sf), 0.0030, 5),
        (6, 0.62, max(11.0, 0.85 * sf), 0.0080, 6),
    )

    for order, sigma, sigw, ridge, iters in stages:
        Rstage = min(55.0, max(30.0, 2.4 * sigw))
        mask = r2a <= Rstage * Rstage
        C = _em_fit(C, Axy, Bxy, bmall, mask, sigma, sigw,
                    ridge, order, iters)

    qv = 8.25 / (L * L)
    u = float(C[0, 0] + (C[0, 3] + C[0, 5]) * qv)
    v = float(C[1, 0] + (C[1, 3] + C[1, 5]) * qv)

    if (not np.isfinite(u)) or (not np.isfinite(v)):
        u, v = float(u0), float(v0)
    if u * u + v * v > 12.0 * 12.0:
        u, v = float(u0), float(v0)
    if abs(u - u0) + abs(v - v0) > 7.0:
        u, v = float(u0), float(v0)

    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))
