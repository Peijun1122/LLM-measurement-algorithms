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
    sig = max(float(sig), 1e-6)
    p = np.maximum(z - 0.6 * sig, 0.0)
    return p, z, sig


def _coarse(pa, pb):
    n = pa.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    rr = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    sa = np.percentile(pa, 99.7) + 1e-9
    sb = np.percentile(pb, 99.7) + 1e-9
    pa = pa / sa
    pb = pb / sb

    c = n // 2
    R = 10
    b0 = pb - np.mean(pb)
    FB = np.fft.fft2(b0)
    cand = [(0.0, 0.0)]

    for s in (10.0, 18.0, 32.0, 48.0):
        w = np.exp(-rr / (2.0 * s * s))
        ma = np.sum(w * pa) / (np.sum(w) + 1e-12)
        a = (pa - ma) * w
        C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a)) * FB).real)
        sub = C[c - R:c + R + 1, c - R:c + R + 1]
        iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
        py, px = c - R + iy, c - R + ix
        dx = float(ix - R)
        dy = float(iy - R)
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
    best_score = -1e9
    for u, v in cand:
        if abs(u) > 10.5 or abs(v) > 10.5:
            continue
        bs = nd.map_coordinates(pb, [Y + v, X + u], order=1, mode='nearest')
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


def _locate(z, cx, cy):
    s = nd.gaussian_filter(z, 0.75, mode='nearest')
    neg = s[s < 0.0]
    if neg.size > 200:
        sig = -np.median(neg) / 0.67448975
    else:
        sig = 1.4826 * np.median(np.abs(s - np.median(s)))
    sig = max(float(sig), 1e-6)

    def peaks(thr):
        mx = nd.maximum_filter(s, size=3, mode='nearest')
        ys, xs = np.where((s >= mx) & (s > thr))
        ok = (ys >= 2) & (ys <= z.shape[0] - 3) & (xs >= 2) & (xs <= z.shape[1] - 3)
        ys, xs = ys[ok], xs[ok]
        r2 = (xs - cx) ** 2 + (ys - cy) ** 2
        keep = r2 <= 75.0 * 75.0
        ys, xs, r2 = ys[keep], xs[keep], r2[keep]
        return ys, xs, r2

    ys, xs, r2 = peaks(2.0 * sig)
    if len(xs) < 12:
        ys, xs, r2 = peaks(1.25 * sig)
    if len(xs) == 0:
        return np.zeros((0, 3), float), 0

    n30 = int(np.sum(r2 <= 30.0 * 30.0))
    if len(xs) > 400:
        order = np.argsort(r2)[:400]
        ys, xs = ys[order], xs[order]

    dy, dx = np.mgrid[-2:3, -2:3]
    cmask = (dx * dx + dy * dy) <= 5
    pts = np.empty((len(xs), 3), float)
    for k in range(len(xs)):
        y, x = int(ys[k]), int(xs[k])
        peak = s[y, x]
        sp = s[y - 2:y + 3, x - 2:x + 3]
        w = np.maximum(sp - 0.25 * peak, 0.0) * cmask
        sw = float(np.sum(w))
        if sw > 1e-12:
            ox = float(np.sum(w * dx) / sw)
            oy = float(np.sum(w * dy) / sw)
            ox = float(np.clip(ox, -1.0, 1.0))
            oy = float(np.clip(oy, -1.0, 1.0))
        else:
            ox = oy = 0.0
        pts[k, 0] = x + ox
        pts[k, 1] = y + oy
        pts[k, 2] = peak
    return pts, n30


def _basis(x, y, L, k):
    xs = (x - 63.5) / L
    ys = (y - 63.5) / L
    one = np.ones_like(xs)
    if k == 3:
        return np.stack([one, xs, ys], axis=1)
    return np.stack([one, xs, ys, xs * xs, xs * ys, ys * ys], axis=1)


def _predict(xy, p, L):
    xs = (xy[:, 0] - 63.5) / L
    ys = (xy[:, 1] - 63.5) / L
    u = p[0, 0] + p[0, 1] * xs + p[0, 2] * ys
    v = p[1, 0] + p[1, 1] * xs + p[1, 2] * ys
    if p.shape[1] >= 6:
        u = u + p[0, 3] * xs * xs + p[0, 4] * xs * ys + p[0, 5] * ys * ys
        v = v + p[1, 3] * xs * xs + p[1, 4] * xs * ys + p[1, 5] * ys * ys
    return np.stack([u, v], axis=1)


def _match(PA, PB, p, L, rmax, rctx):
    if len(PA) == 0 or len(PB) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    rr = (PA[:, 0] - 63.5) ** 2 + (PA[:, 1] - 63.5) ** 2
    A = PA[rr <= rctx * rctx]
    if len(A) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)

    pred = A[:, :2] + _predict(A[:, :2], p, L)
    inside = (
        (pred[:, 0] >= 1.0) & (pred[:, 0] <= 126.0) &
        (pred[:, 1] >= 1.0) & (pred[:, 1] <= 126.0)
    )
    A = A[inside]
    pred = pred[inside]
    if len(A) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)

    dx = pred[:, 0][:, None] - PB[:, 0][None, :]
    dy = pred[:, 1][:, None] - PB[:, 1][None, :]
    D2 = dx * dx + dy * dy
    ia = np.argmin(D2, axis=1)
    rows = np.arange(len(A))
    da = np.sqrt(D2[rows, ia])
    ib = np.argmin(D2, axis=0)
    keep = (ib[ia] == rows) & (da <= rmax)
    if not np.any(keep):
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    Axy = A[keep, :2]
    Bxy = PB[ia[keep], :2]
    disp = Bxy - Axy
    return Axy, disp, da[keep]


def _fit_model(p, xy, disp, md, L, order, sigw, ridge):
    n = len(xy)
    if n < 2:
        return p
    k = 6 if (order == 6 and n >= 8) else 3

    rr = (xy[:, 0] - 63.5) ** 2 + (xy[:, 1] - 63.5) ** 2
    base = np.exp(-rr / (2.0 * sigw * sigw))
    base *= 1.0 / (1.0 + (md / 1.2) ** 2)
    if np.sum(base) <= 1e-10:
        return p

    Bm = _basis(xy[:, 0], xy[:, 1], L, k)
    if k == 3:
        cur = p[:, :3].copy()
    else:
        cur = p[:, :6].copy()
        if np.all(cur[:, 3:] == 0.0) and p.shape[0] == 2:
            pass
    coef = np.zeros((2, k), float)
    coef[:, :] = cur

    for it in range(4):
        pred = Bm @ coef.T
        res = np.hypot(disp[:, 0] - pred[:, 0], disp[:, 1] - pred[:, 1])
        med = float(np.median(res))
        sc = max(1.4826 * med, 0.10)
        rw = 1.0 / (1.0 + (res / (1.8 * sc)) ** 2)
        w = base * rw
        sw = float(np.sum(w))
        if sw <= 1e-10:
            break
        H = Bm.T @ (Bm * w[:, None])
        rhs = Bm.T @ (w[:, None] * disp)
        tr = float(np.trace(H)) + 1e-12
        pen = np.zeros(k, float)
        pen[1:3] += 1e-4 * tr
        if k == 6:
            pen[3:6] += ridge * tr
        H[np.arange(k), np.arange(k)] += pen + 1e-10
        try:
            nc = np.linalg.solve(H, rhs).T
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(nc)):
            break
        coef = nc

    out = np.zeros((2, 6), float)
    out[:, :k] = coef
    out[:, 0] = np.clip(out[:, 0], -10.0, 10.0)
    return out


def estimate(A, B, G):
    pa, za, _ = _prep(A, G)
    pb, zb, _ = _prep(B, G)

    u0, v0 = _coarse(pa, pb)

    PA, n30 = _locate(za, 63.5, 63.5)
    PB, _ = _locate(zb, 63.5 + u0, 63.5 + v0)

    if len(PA) < 3 or len(PB) < 3:
        return float(np.clip(u0, -12.0, 12.0)), float(np.clip(v0, -12.0, 12.0))

    if n30 < 55:
        R = 44.0
        rseq = (4.2, 3.3, 2.6, 2.1, 1.7, 1.4)
        sigs = (30.0, 27.0, 24.0, 20.5, 17.0, 14.0)
        sigloc = 12.0
    elif n30 < 150:
        R = 37.0
        rseq = (3.8, 3.0, 2.4, 1.9, 1.55, 1.25)
        sigs = (26.0, 24.0, 21.0, 18.0, 15.0, 12.0)
        sigloc = 10.0
    else:
        R = 31.0
        rseq = (3.5, 2.7, 2.2, 1.75, 1.45, 1.15)
        sigs = (22.0, 20.0, 18.0, 15.0, 12.5, 10.0)
        sigloc = 8.0

    L = 24.0
    p = np.zeros((2, 6), float)
    p[0, 0], p[1, 0] = u0, v0
    orders = (3, 3, 6, 6, 6, 6)

    last_ok = 0
    for rmax, order, sigw in zip(rseq, orders, sigs):
        axy, ad, md = _match(PA, PB, p, L, rmax, R)
        last_ok = len(axy)
        if len(axy) >= 3:
            p = _fit_model(p, axy, ad, md, L, order, sigw, 0.0025)

    # A final local residual correction around the centre allows shear or
    # higher-order structure that the smooth polynomial cannot represent.
    axy, ad, md = _match(PA, PB, p, L, 1.5, R * 0.7)
    local_corr = np.zeros(2, float)
    if len(axy) >= 1:
        pred = _predict(axy, p, L)
        res = ad - pred
        rr = (axy[:, 0] - 63.5) ** 2 + (axy[:, 1] - 63.5) ** 2
        w = np.exp(-rr / (2.0 * sigloc * sigloc))
        rn = np.hypot(res[:, 0], res[:, 1])
        w = w / (1.0 + (rn / 2.0) ** 2)
        sw = float(np.sum(w))
        sw2 = float(np.sum(w * w))
        if sw > 1e-10:
            corr = np.array([np.sum(w * res[:, 0]) / sw,
                             np.sum(w * res[:, 1]) / sw])
            corr = np.clip(corr, -2.0, 2.0)
            neff = sw * sw / (sw2 + 1e-12)
            local_corr = corr * (neff / (neff + 2.0))

    qv = 8.25 / (L * L)
    u = float(p[0, 0] + (p[0, 3] + p[0, 5]) * qv + local_corr[0])
    v = float(p[1, 0] + (p[1, 3] + p[1, 5]) * qv + local_corr[1])

    if (not np.isfinite(u)) or (not np.isfinite(v)) or last_ok < 3:
        u, v = float(u0), float(v0)
    if u * u + v * v > 11.5 * 11.5:
        u, v = float(u0), float(v0)
    if abs(u - u0) + abs(v - v0) > 12.0:
        u, v = float(u0), float(v0)

    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))
