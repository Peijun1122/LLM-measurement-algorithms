import numpy as np
from scipy import ndimage as nd


def _par3(l, m, r):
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
    p = np.maximum(z - 0.65 * sig, 0.0)
    return p


def _coarse(pa, pb):
    n = pa.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    rr = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    c = n // 2
    R = 10
    b0 = pb - np.mean(pb)
    FB = np.fft.fft2(b0)
    cand = [(0.0, 0.0)]

    for s in (10.0, 20.0, 36.0, 56.0):
        w = np.exp(-rr / (2.0 * s * s))
        ma = np.sum(w * pa) / (np.sum(w) + 1e-12)
        a = (pa - ma) * w
        C = np.fft.fftshift(
            np.fft.ifft2(np.conj(np.fft.fft2(a)) * FB).real
        )
        sub = C[c - R:c + R + 1, c - R:c + R + 1]
        iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
        py, px = c - R + iy, c - R + ix
        dx = float(ix - R)
        dy = float(iy - R)
        if 0 < px < n - 1:
            dx += _par3(C[py, px - 1], C[py, px], C[py, px + 1])
        if 0 < py < n - 1:
            dy += _par3(C[py - 1, px], C[py, px], C[py + 1, px])
        if np.isfinite(dx) and np.isfinite(dy):
            cand.append((dx, dy))

    best = (0.0, 0.0)
    best_score = -1e9
    wcache = []
    for s in (8.0, 14.0):
        w = np.exp(-rr / (2.0 * s * s))
        wcache.append((w, np.sum(w) + 1e-12))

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


def _patch_corr(a, b, win, R):
    w = a.shape[0]
    c = w // 2
    aa = (a - np.mean(a)) * win
    bb = (b - np.mean(b)) * win
    na = np.sqrt(np.sum(aa * aa))
    nb = np.sqrt(np.sum(bb * bb))
    if na < 1e-9 or nb < 1e-9:
        return 0.0, 0.0, 0.0
    fa = np.fft.fft2(aa)
    fb = np.fft.fft2(bb)
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(fa) * fb).real
    ) / (na * nb)
    R = min(R, c - 2)
    sub = C[c - R:c + R + 1, c - R:c + R + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    py, px = c - R + iy, c - R + ix
    pk = C[py, px]
    med = np.median(C)
    mad = np.median(np.abs(C - med))
    sig = 1.4826 * mad + 1e-7
    snr = (pk - med) / sig

    def off3(l, m, r):
        if l > 0.0 and m > 0.0 and r > 0.0:
            return _par3(np.log(l), np.log(m), np.log(r))
        return _par3(l, m, r)

    dx = float(px - c)
    dy = float(py - c)
    if px > 0 and px < w - 1:
        dx += off3(C[py, px - 1], pk, C[py, px + 1])
    if py > 0 and py < w - 1:
        dy += off3(C[py - 1, px], pk, C[py + 1, px])

    q = max(snr - 3.0, 0.03)
    q *= float(np.clip(pk / 0.18, 0.25, 2.5))
    if not np.isfinite(dx) or not np.isfinite(dy):
        return 0.0, 0.0, 0.0
    return float(dx), float(dy), float(q)


def _basis(px, py, L):
    x = (px - 63.5) / L
    y = (py - 63.5) / L
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)


def _eval_field(coef, px, py, L):
    x = (px - 63.5) / L
    y = (py - 63.5) / L
    b = np.array([1.0, x, y, x * x, x * y, y * y])
    return float(coef[0] @ b), float(coef[1] @ b)


def _fit_field(pts, disp, qual, L, sigw, ridge, smin, smax):
    pts = np.asarray(pts, float)
    D = np.asarray(disp, float)
    q = np.asarray(qual, float)
    if len(pts) < 4 or np.sum(q) < 1e-8:
        u = float(np.average(D[:, 0], weights=np.maximum(q, 1e-6))) if len(pts) else 0.0
        v = float(np.average(D[:, 1], weights=np.maximum(q, 1e-6))) if len(pts) else 0.0
        c = np.zeros((2, 6), dtype=float)
        c[0, 0], c[1, 0] = u, v
        return c

    Bm = _basis(pts[:, 0], pts[:, 1], L)
    rr = (pts[:, 0] - 63.5) ** 2 + (pts[:, 1] - 63.5) ** 2
    base = q * np.exp(-rr / (2.0 * sigw * sigw))
    base /= (np.mean(base) + 1e-12)
    w = np.maximum(base, 1e-7)
    coef = np.zeros((2, 6), dtype=float)

    for it in range(4):
        H = Bm.T @ (Bm * w[:, None])
        tr = float(np.trace(H)) + 1e-12
        H += np.eye(6) * (1e-7 * tr + 1e-12)
        H[3, 3] += ridge * tr
        H[4, 4] += ridge * tr
        H[5, 5] += ridge * tr
        rhs = Bm.T @ (w[:, None] * D)
        try:
            coef = np.linalg.solve(H, rhs).T
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(coef)):
            coef = np.zeros((2, 6), dtype=float)
            coef[0, 0] = np.average(D[:, 0], weights=w)
            coef[1, 0] = np.average(D[:, 1], weights=w)
            break
        if it == 3:
            break
        pred = Bm @ coef.T
        res = np.hypot(D[:, 0] - pred[:, 0], D[:, 1] - pred[:, 1])
        med = float(np.median(res))
        sc = float(np.clip(2.5 * 1.4826 * med, smin, smax))
        rw = 1.0 / (1.0 + (res / (sc + 1e-9)) ** 2)
        w = np.maximum(base * rw, 1e-7)
    return coef


def _warp(B, coef, L):
    n = B.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    x = (X - 63.5) / L
    y = (Y - 63.5) / L
    U = (coef[0, 0] + coef[0, 1] * x + coef[0, 2] * y +
         coef[0, 3] * x * x + coef[0, 4] * x * y + coef[0, 5] * y * y)
    V = (coef[1, 0] + coef[1, 1] * x + coef[1, 2] * y +
         coef[1, 3] * x * x + coef[1, 4] * x * y + coef[1, 5] * y * y)
    return nd.map_coordinates(
        B, [Y + V, X + U], order=3, mode='constant', cval=0.0,
        prefilter=True
    )


def estimate(A, B, G):
    pa = _prep(A, G)
    pb = _prep(B, G)
    scale = np.percentile(np.concatenate([pa.ravel(), pb.ravel()]),
                          99.7) + 1e-6
    pa /= scale
    pb /= scale

    u0, v0 = _coarse(pa, pb)
    L = 32.0
    coef = np.zeros((2, 6), dtype=float)
    coef[0, 0], coef[1, 0] = u0, v0

    configs = (
        (32, (-40, -20, 0, 20, 40), 8, 36.0, 0.0008, 0.30, 1.6),
        (24, (-32, -16, 0, 16, 32), 5, 26.0, 0.0040, 0.16, 0.8),
        (20, (-16, -8, 0, 8, 16), 4, 17.0, 0.0100, 0.12, 0.6),
    )

    for w, offs, R, sigw, ridge, smin, smax in configs:
        bw = _warp(pb, coef, L)
        win = np.outer(np.hanning(w), np.hanning(w))
        pts = []
        disp = []
        qual = []
        for oy in offs:
            for ox in offs:
                cy = 63.5 + oy
                cx = 63.5 + ox
                y0 = int(round(cy - (w - 1) / 2.0))
                x0 = int(round(cx - (w - 1) / 2.0))
                if y0 < 0 or x0 < 0 or y0 + w > 128 or x0 + w > 128:
                    continue
                dx, dy, q = _patch_corr(
                    pa[y0:y0 + w, x0:x0 + w],
                    bw[y0:y0 + w, x0:x0 + w],
                    win, R
                )
                if q <= 0.0:
                    continue
                pu, pv = _eval_field(coef, cx, cy, L)
                pts.append((cx, cy))
                disp.append((pu + dx, pv + dy))
                qual.append(q)
        if len(pts) >= 5:
            coef = _fit_field(
                pts, disp, qual, L, sigw, ridge, smin, smax
            )

    qv = 8.25 / (L * L)
    u = float(coef[0, 0] + (coef[0, 3] + coef[0, 5]) * qv)
    v = float(coef[1, 0] + (coef[1, 3] + coef[1, 5]) * qv)

    if not np.isfinite(u) or not np.isfinite(v):
        u, v = float(u0), float(v0)
    if u * u + v * v > 14.0 * 14.0:
        u, v = float(u0), float(v0)
    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))
