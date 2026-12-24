import numpy as np
from scipy import ndimage as nd

N = 64
C = 31.5
Y, X = np.mgrid[:N, :N].astype(float)
RY = Y - C
RX = X - C
W_CAND = np.exp(-(RX * RX + RY * RY) / (2.0 * 11.0 ** 2))
W_COST = np.exp(-(RX * RX + RY * RY) / (2.0 * 7.0 ** 2))
CY0, CY1, CX0, CX1 = 27, 37, 27, 37       # central 10x10 inside 64x64 crop


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(img, bg):
    d = np.asarray(img, float) - np.asarray(bg, float)
    d = d - np.median(d)
    return np.clip(d, 0.0, None)


def _pyramid(img, levels):
    p = [img]
    for _ in range(levels - 1):
        p.append(nd.gaussian_filter(p[-1], 1.15)[::2, ::2])
    return p[::-1]


def _candidates(a, b, radius=14, keep=2):
    fa = np.fft.rfft2(a * W_CAND)
    fb = np.fft.rfft2(b)
    c = np.fft.fftshift(np.fft.irfft2(np.conj(fa) * fb, s=(N, N))).real
    cen = N // 2
    S = c[cen - radius:cen + radius + 1, cen - radius:cen + radius + 1]
    mx = nd.maximum_filter(S, size=3)
    smax = float(S.max())
    if smax <= 0.0:
        return [(0.0, 0.0)]
    pk = (S == mx) & (S > 0.22 * smax)
    pk[[0, -1], :] = False
    pk[:, [0, -1]] = False
    ii, jj = np.nonzero(pk)
    if len(ii) == 0:
        i, j = np.unravel_index(np.argmax(S), S.shape)
        ii = np.array([i]); jj = np.array([j])
    order = np.argsort(-S[ii, jj])[:keep]
    out = []
    for k in order:
        i = int(ii[k]); j = int(jj[k])
        u = (j - radius) + _p3(S[i, j - 1], S[i, j], S[i, j + 1])
        v = (i - radius) + _p3(S[i - 1, j], S[i, j], S[i + 1, j])
        out.append((float(u), float(v)))
    if all(np.hypot(u, v) > 1.5 for u, v in out):
        out.append((0.0, 0.0))
    return out


def _flow_level(a, b, U, V, sig, iters, lim):
    h, w = a.shape
    yy0, xx0 = np.mgrid[:h, :w].astype(float)
    cb = nd.spline_filter(b, 3, mode='nearest')
    ay, ax = np.gradient(a)

    for _ in range(iters):
        bw = nd.map_coordinates(cb, [yy0 + V, xx0 + U], order=3,
                                mode='nearest', prefilter=False)
        by, bx = np.gradient(bw)
        gx = 0.5 * (ax + bx)
        gy = 0.5 * (ay + by)
        r = bw - a

        med = np.median(r)
        sc = 1.4826 * np.median(np.abs(r - med)) + 1e-8
        rms = np.sqrt(np.mean(r * r)) + 1e-8
        sc = max(sc, 0.25 * rms)
        inside = (yy0 + V >= 0.0) & (yy0 + V <= h - 1.0) & \
                 (xx0 + U >= 0.0) & (xx0 + U <= w - 1.0)
        wt = inside / (1.0 + (r / (2.2 * sc)) ** 2)

        st = np.stack([
            wt * gx * gx,
            wt * gx * gy,
            wt * gy * gy,
            -wt * gx * r,
            -wt * gy * r
        ])
        st = nd.gaussian_filter(st, sigma=(0.0, sig, sig), mode='nearest')
        Sxx, Sxy, Syy, Bx, By = st[0], st[1], st[2], st[3], st[4]

        tr = np.maximum(Sxx + Syy, 0.0)
        medtr = float(np.median(tr)) + 1e-8
        lam = 1.5e-3 * tr + 1.0e-4 * medtr + 1e-10
        a11 = Sxx + lam
        a22 = Syy + lam
        det = np.maximum(a11 * a22 - Sxy * Sxy, 1e-14)

        du = (Bx * a22 - By * Sxy) / det
        dv = (By * a11 - Bx * Sxy) / det
        du = np.clip(np.where(np.isfinite(du), du, 0.0), -lim, lim)
        dv = np.clip(np.where(np.isfinite(dv), dv, 0.0), -lim, lim)

        U = U + du
        V = V + dv
        U = np.clip(U, -radius_safe(h), radius_safe(h))
        V = np.clip(V, -radius_safe(h), radius_safe(h))

    return U, V


def radius_safe(h):
    # coarse levels must not search farther than the window can support
    return 10.0 if h <= 8 else 18.0


def _score(a, b, U, V):
    cb = nd.spline_filter(b, 3, mode='nearest')
    yy, xx = np.mgrid[:N, :N].astype(float)
    bw = nd.map_coordinates(cb, [yy + V, xx + U], order=3,
                            mode='nearest', prefilter=False)
    r = bw - a
    sc = np.sqrt((W_COST * a * a).sum() / (W_COST.sum() + 1e-12)) + 1e-9
    return float((W_COST * np.log1p((r / (2.0 * sc)) ** 2)).sum())


def estimate(A, B, G):
    A = np.asarray(A, float)[32:96, 32:96]
    B = np.asarray(B, float)[32:96, 32:96]
    G = np.asarray(G, float)[32:96, 32:96]

    a = _prep(A, G)
    b = _prep(B, G)

    levels = 4
    pa = _pyramid(a, levels)       # 8, 16, 32, 64
    pb = _pyramid(b, levels)
    starts = _candidates(a, b, radius=14, keep=2)

    sigmas = (2.0, 1.9, 2.0, 2.4)
    iters = (8, 7, 6, 6)

    best = None
    for u0, v0 in starts:
        U = np.full((pa[0].shape[0], pa[0].shape[1]), u0 / 8.0, float)
        V = np.full_like(U, v0 / 8.0)

        for lev in range(levels):
            aa, bb = pa[lev], pb[lev]
            h, w = aa.shape
            if lev > 0:
                U = nd.zoom(U, (h / U.shape[0], w / U.shape[1]), order=1) * \
                    (h / U.shape[0])
                V = nd.zoom(V, (h / V.shape[0], w / V.shape[1]), order=1) * \
                    (w / V.shape[1])
                if U.shape != (h, w):
                    U = U[:h, :w]; V = V[:h, :w]
            lim = 0.50 if h <= 8 else (0.65 if h <= 16 else 0.90)
            U, V = _flow_level(aa, bb, U, V, sigmas[lev], iters[lev], lim)

        score = _score(a, b, U, V)
        if best is None or score < best[0] - 1e-9:
            best = (score, U, V)

    _, U, V = best
    u = float(U[CY0:CY1, CX0:CX1].mean())
    v = float(V[CY0:CY1, CX0:CX1].mean())
    return u, v
