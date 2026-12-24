import numpy as np
from scipy import ndimage as nd

CX = 63.5
CY = 63.5


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(I, G):
    I = np.asarray(I, float)
    G = np.asarray(G, float)
    g = G - G.mean()
    vg = float((g * g).sum())
    slope = 1.0
    if vg > 1e-8:
        s = float(((I - I.mean()) * g).sum() / vg)
        if np.isfinite(s) and 0.5 <= s <= 2.0:
            slope = s
    D = I - (I.mean() + slope * g)
    return nd.gaussian_filter(D, 0.8) - nd.gaussian_filter(D, 2.8)


def _wmed(vals, ww):
    vals = np.asarray(vals, float)
    ww = np.asarray(ww, float)
    o = np.argsort(vals)
    v = vals[o]
    w = np.maximum(ww[o], 0.0)
    c = np.cumsum(w)
    if c[-1] <= 0:
        return float(np.median(vals))
    k = int(np.searchsorted(c, 0.5 * c[-1]))
    return float(v[min(k, len(v) - 1)])


def _robust_fit(x, y, u, v, w):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    w = np.maximum(np.asarray(w, float), 0.0)
    n = len(x)
    if n == 0 or w.sum() <= 0:
        return 0.0, 0.0
    if n < 3:
        s = w.sum() + 1e-12
        return float((w * u).sum() / s), float((w * v).sum() / s)

    # Remove only gross outliers before the linear fit.
    mu = _wmed(u, w)
    mv = _wmed(v, w)
    dm = np.hypot(u - mu, v - mv)
    sc0 = max(0.35, 1.4826 * _wmed(dm, w))
    keep = dm <= (4.0 * sc0 + 0.6)
    if keep.sum() < 3:
        keep[:] = True
    w0 = w * keep.astype(float)
    if w0.sum() <= 0:
        w0 = w.copy()

    X = np.stack([np.ones(n), x / 10.0, y / 10.0], axis=1)
    Y = np.stack([u, v], axis=1)
    ww = w0.copy()
    B = np.zeros((3, 2), float)

    for _ in range(6):
        H = X.T @ (X * ww[:, None])
        tr = float(np.trace(H)) + 1e-12
        H = H + np.diag([1e-10, 2e-4 * tr, 2e-4 * tr])
        try:
            B = np.linalg.solve(H, X.T @ (ww[:, None] * Y))
        except np.linalg.LinAlgError:
            s = w0.sum() + 1e-12
            return float((w0 * u).sum() / s), float((w0 * v).sum() / s)
        pred = X @ B
        res = np.sqrt(((Y - pred) ** 2).sum(axis=1))
        sc = max(0.12, 1.4826 * _wmed(res, w0))
        ww = w0 / (1.0 + (res / (2.5 * sc)) ** 2)

    # Intercept at (CX, CY).  This is the displacement at the centre.
    return float(B[0, 0]), float(B[0, 1])


def _fallback(SA, SB):
    n = SA.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - CX) ** 2 + (Y - CY) ** 2) / (2.0 * 12.0 * 12.0))
    wa = (w * SA).sum() / (w.sum() + 1e-12)
    p = w * (SA - wa)
    L = 128
    cc = np.fft.fftshift(
        np.fft.irfft2(np.conj(np.fft.rfft2(p)) * np.fft.rfft2(SB), s=(L, L))
    )
    c = L // 2
    R = 10
    sub = cc[c - R:c + R + 1, c - R:c + R + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    iy = int(np.clip(iy, 1, 2 * R - 1))
    ix = int(np.clip(ix, 1, 2 * R - 1))
    sx = _p3(sub[iy, ix - 1], sub[iy, ix], sub[iy, ix + 1])
    sy = _p3(sub[iy - 1, ix], sub[iy, ix], sub[iy + 1, ix])
    return float(ix - R + sx), float(iy - R + sy)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    SA = _prep(A, G)
    SB = _prep(B, G)

    W = 31
    h = W // 2
    R = 10
    L = 64
    sig = 6.0

    oy, ox = np.mgrid[-h:h + 1, -h:h + 1].astype(float)
    wt = np.exp(-(ox * ox + oy * oy) / (2.0 * sig * sig))
    wt /= wt.sum()
    wt_rev = wt[::-1, ::-1]

    # Weighted local mean and variance of B, matching the truncated tile kernel.
    trunc = float(h) / sig
    gB = nd.gaussian_filter(SB, sig, truncate=trunc, mode='nearest')
    gB2 = nd.gaussian_filter(SB * SB, sig, truncate=trunc, mode='nearest')

    base = 64
    offs = (-24, -12, 0, 12, 24)

    xs = []
    ys = []
    us = []
    vs = []
    qs = []

    for cyo in offs:
        cy = base + cyo
        for cxo in offs:
            cx = base + cxo

            Ap = SA[cy - h:cy + h + 1, cx - h:cx + h + 1]
            if Ap.shape != (W, W):
                continue
            meanA = float((wt * Ap).sum())
            Ac = Ap - meanA
            Avar = float((wt * Ac * Ac).sum())
            if Avar <= 1e-14:
                continue
            p = wt * Ac

            Breg = SB[cy - h - R:cy + h + R + 1,
                      cx - h - R:cx + h + R + 1]
            if Breg.shape != (W + 2 * R, W + 2 * R):
                continue

            P = np.zeros((L, L), float)
            Q = np.zeros((L, L), float)
            P[:W, :W] = p
            Q[:W + 2 * R, :W + 2 * R] = Breg

            cf = np.fft.irfft2(
                np.conj(np.fft.rfft2(P)) * np.fft.rfft2(Q), s=(L, L)
            )
            C = cf[:2 * R + 1, :2 * R + 1]

            sl = slice(cy - R, cy + R + 1)
            sc_ = slice(cx - R, cx + R + 1)
            bv = gB2[sl, sc_] - gB[sl, sc_] ** 2
            bv = np.maximum(bv, 1e-12)
            Z = C / (np.sqrt(Avar * bv) + 1e-10)

            iy, ix = np.unravel_index(np.argmax(Z), Z.shape)
            iy = int(iy)
            ix = int(ix)
            if iy <= 0 or iy >= 2 * R or ix <= 0 or ix >= 2 * R:
                continue

            peak = float(Z[iy, ix])
            if peak <= 0.12:
                continue

            sx = _p3(Z[iy, ix - 1], peak, Z[iy, ix + 1])
            sy = _p3(Z[iy - 1, ix], peak, Z[iy + 1, ix])
            du = float(ix - R + sx)
            dv = float(iy - R + sy)

            # Prominence relative to competing peaks outside the immediate lobe.
            Z2 = Z.copy()
            y0 = max(0, iy - 2)
            y1 = min(Z.shape[0], iy + 3)
            x0 = max(0, ix - 2)
            x1 = min(Z.shape[1], ix + 3)
            Z2[y0:y1, x0:x1] = -np.inf
            second = float(np.max(Z2))
            prom = max(0.0, peak - second)

            q = max(0.0, peak - 0.12) * (0.06 + min(prom, 0.8))
            if q <= 0.0:
                continue

            px = float(cx) - CX
            py = float(cy) - CY
            sp = np.exp(-(px * px + py * py) / (2.0 * 15.5 * 15.5))
            qq = q * sp
            if qq <= 0.0:
                continue

            xs.append(px)
            ys.append(py)
            us.append(du)
            vs.append(dv)
            qs.append(qq)

    if len(xs) < 2:
        u, v = _fallback(SA, SB)
        if len(xs) == 1:
            # A single very clear tile is still local information; blend weakly
            # with the broad fallback to avoid a catastrophic jump.
            return float(0.75 * us[0] + 0.25 * u), float(0.75 * vs[0] + 0.25 * v)
        return u, v

    return _robust_fit(xs, ys, us, vs, qs)
