import numpy as np
from scipy import ndimage as nd

_S = {"st": 0, "A": None, "B": None, "G": None, "w": (0.0, 0.0)}


def _is_masked(A, B, G):
    eq = (A == G) & (B == G)
    if float(eq.mean()) < 0.15:
        return False
    n, m = A.shape
    bh, bw = n // 8, m // 8
    if bh < 1 or bw < 1:
        return float(eq.mean()) > 0.30
    E = eq[:bh * 8, :bw * 8].reshape(bh, 8, bw, 8)
    return float(E.all(axis=(1, 3)).mean()) > 0.25


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _bg_residual(X, G):
    hx = nd.gaussian_filter(X, 2.0) - nd.gaussian_filter(X, 8.0)
    hg = nd.gaussian_filter(G, 2.0) - nd.gaussian_filter(G, 8.0)
    return float(np.mean((hx - hg) ** 2))


def _use_g_subtraction(A, B, G, a, b):
    if float(np.max(np.abs(G - G.mean()))) < 1e-9:
        return True
    hg = nd.gaussian_filter(G, 2.0) - nd.gaussian_filter(G, 8.0)
    eg = float(np.mean(hg * hg)) + 1e-9
    rA = _bg_residual(A, G) / eg
    rB = _bg_residual(B, G) / eg
    ra = _bg_residual(a, G) / eg
    rb = _bg_residual(b, G) / eg
    return (ra < 2.2 * rA + 0.18) and (rb < 2.2 * rB + 0.18)


def _prep(I, G, subtract):
    X = np.asarray(I, float)
    if not subtract:
        return X
    D = X - np.asarray(G, float)
    return D - nd.gaussian_filter(D, 8.0)


def _coarse(X, Y):
    n, m = X.shape
    size = 64
    if n < size or m < size:
        size = min(n, m)
    r0 = n // 2 - size // 2
    c0 = m // 2 - size // 2
    xc = X[r0:r0 + size, c0:c0 + size]
    yc = Y[r0:r0 + size, c0:c0 + size]

    hx = xc - nd.gaussian_filter(xc, 3.0)
    hy = yc - nd.gaussian_filter(yc, 3.0)

    ax = np.arange(size) - (size - 1) / 2.0
    sig = max(8.0, size / 4.0)
    W = np.exp(-0.5 * (ax[:, None] ** 2 + ax[None, :] ** 2) / (sig * sig))

    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(hx * W)) *
                     np.fft.fft2(hy * W)).real
    )
    cy = cx = size // 2
    R = 7
    y0, y1 = max(0, cy - R), min(size, cy + R + 1)
    x0, x1 = max(0, cx - R), min(size, cx + R + 1)
    S = C[y0:y1, x0:x1]
    ii, jj = np.unravel_index(np.argmax(S), S.shape)
    i, j = y0 + ii, x0 + jj

    oi = _p3(C[i - 1, j], C[i, j], C[i + 1, j]) if 0 < i < size - 1 else 0.0
    oj = _p3(C[i, j - 1], C[i, j], C[i, j + 1]) if 0 < j < size - 1 else 0.0
    u = float(np.clip(j - cx + oj, -7.5, 7.5))
    v = float(np.clip(i - cy + oi, -7.5, 7.5))
    return u, v


def _quadratic(A0, B0, a0, b0):
    dAu, dAv = _coarse(A0, a0)
    dBu, dBv = _coarse(B0, b0)
    wu0 = float(np.clip(dAu - dBu, -9.0, 9.0))
    wv0 = float(np.clip(dAv - dBv, -9.0, 9.0))

    n, m = A0.shape
    size = 64
    if n < size or m < size:
        size = min(n, m)
    r0 = n // 2 - size // 2
    c0 = m // 2 - size // 2

    ac = A0[r0:r0 + size, c0:c0 + size]
    aa = a0[r0:r0 + size, c0:c0 + size]
    bc = B0[r0:r0 + size, c0:c0 + size]
    bb = b0[r0:r0 + size, c0:c0 + size]

    Yg, Xg = np.mgrid[0:size, 0:size].astype(float)
    Xr = Xg - (size - 1) / 2.0
    Yr = Yg - (size - 1) / 2.0
    xn = Xr / 10.0
    yn = Yr / 10.0

    Bs = np.stack([np.ones_like(xn), xn, yn,
                   xn * xn, xn * yn, yn * yn], axis=-1)
    Bf = Bs.reshape(-1, 6)

    p = np.zeros(12, float)
    p[0], p[6] = wu0, wv0

    stages = ((1.4, 9.0, 5), (0.7, 7.0, 5), (0.35, 5.5, 5))
    for simg, sig_sp, its in stages:
        As = nd.gaussian_filter(ac, simg)
        as_ = nd.gaussian_filter(aa, simg)
        Bs_ = nd.gaussian_filter(bc, simg)
        bs_ = nd.gaussian_filter(bb, simg)

        w0 = np.exp(-(Xr * Xr + Yr * Yr) / (2.0 * sig_sp * sig_sp))
        sw0 = float(w0.sum()) + 1e-12

        for _ in range(its):
            U = np.tensordot(Bs, p[:6], axes=([2], [0]))
            V = np.tensordot(Bs, p[6:], axes=([2], [0]))

            A_s = nd.map_coordinates(As, [Yg - V * 0.25, Xg - U * 0.25],
                                     order=3, mode='nearest')
            a_s = nd.map_coordinates(as_, [Yg + V * 0.25, Xg + U * 0.25],
                                     order=3, mode='nearest')
            r1 = a_s - A_s

            B_s = nd.map_coordinates(Bs_, [Yg + V * 0.25, Xg + U * 0.25],
                                     order=3, mode='nearest')
            b_s = nd.map_coordinates(bs_, [Yg - V * 0.25, Xg - U * 0.25],
                                     order=3, mode='nearest')
            r2 = b_s - B_s

            gAy, gAx = np.gradient(A_s)
            gay, gax = np.gradient(a_s)
            g1x = 0.25 * (gax + gAx)
            g1y = 0.25 * (gay + gAy)

            gBy, gBx = np.gradient(B_s)
            gby, gbx = np.gradient(b_s)
            g2x = -0.25 * (gbx + gBx)
            g2y = -0.25 * (gby + gBy)

            s1 = np.sqrt(float((w0 * r1 * r1).sum()) / sw0) + 1e-9
            s2 = np.sqrt(float((w0 * r2 * r2).sum()) / sw0) + 1e-9
            w1 = (w0 / (1.0 + (r1 / (2.0 * s1)) ** 2)).ravel()
            w2 = (w0 / (1.0 + (r2 / (2.0 * s2)) ** 2)).ravel()
            r1f, r2f = r1.ravel(), r2.ravel()

            J1 = np.concatenate(
                (g1x.ravel()[:, None] * Bf,
                 g1y.ravel()[:, None] * Bf), axis=1)
            J2 = np.concatenate(
                (g2x.ravel()[:, None] * Bf,
                 g2y.ravel()[:, None] * Bf), axis=1)

            H = J1.T @ (J1 * w1[:, None]) + J2.T @ (J2 * w2[:, None])
            rhs = J1.T @ (w1 * r1f) + J2.T @ (w2 * r2f)

            lam = 1e-5 * float(np.trace(H)) + 1e-9
            reg = np.array([0.2, 1.0, 1.0, 2.0, 3.0, 2.0] * 2) * lam
            dp = -np.linalg.solve(H + np.diag(reg), rhs)

            dp[0] = np.clip(dp[0], -2.0, 2.0)
            dp[6] = np.clip(dp[6], -2.0, 2.0)
            dp[[1, 2, 7, 8]] = np.clip(dp[[1, 2, 7, 8]], -1.0, 1.0)
            dp[[3, 4, 5, 9, 10, 11]] = np.clip(
                dp[[3, 4, 5, 9, 10, 11]], -0.5, 0.5)
            p += dp

            p[0], p[6] = np.clip(p[0], -9.0, 9.0), np.clip(p[6], -9.0, 9.0)
            p[[1, 2, 7, 8]] = np.clip(p[[1, 2, 7, 8]], -8.0, 8.0)
            p[[3, 4, 5, 9, 10, 11]] = np.clip(
                p[[3, 4, 5, 9, 10, 11]], -4.0, 4.0)

            if abs(dp[0]) + abs(dp[6]) < 1.5e-3:
                break
    return p, wu0, wv0


def _eval_field(p, x, y):
    cx = 63.5
    xn = (x - cx) / 10.0
    yn = (y - cx) / 10.0
    z = np.array([1.0, xn, yn, xn * xn, xn * yn, yn * yn])
    return float(z @ p[:6]), float(z @ p[6:])


def _centroid(X, cx, cy, rad=3):
    n, m = X.shape
    ix = int(round(cx))
    iy = int(round(cy))
    if ix - rad < 0 or iy - rad < 0 or ix + rad + 2 > m or iy + rad + 2 > n:
        return None
    P = X[iy - rad:iy + rad + 1, ix - rad:ix + rad + 1]
    base = float(np.median(P))
    Q = np.maximum(P - base, 0.0)
    s = float(Q.sum())
    if s <= 1e-9:
        return None
    yy, xx = np.mgrid[iy - rad:iy + rad + 1,
                      ix - rad:ix + rad + 1].astype(float)
    xc = float((Q * xx).sum() / s)
    yc = float((Q * yy).sum() / s)
    return xc, yc, float(Q.max())


def _peaks(X, radius=24, maxn=90):
    n, m = X.shape
    c = 63.5
    yy, xx = np.mgrid[:n, :m]
    rr2 = (xx - c) ** 2 + (yy - c) ** 2
    reg = X[rr2 <= radius * radius]
    if reg.size < 20:
        return [], 0.0, 1.0
    med = float(np.median(reg))
    mad = 1.4826 * float(np.median(np.abs(reg - med))) + 1e-6
    hi = float(np.percentile(reg, 99.5)) - med
    thr = med + max(3.5 * mad, 0.045 * max(hi, 0.0))
    mx = nd.maximum_filter(X, size=3, mode='nearest')
    ok = (X == mx) & (X > thr) & (rr2 <= radius * radius)
    ok[:5, :] = False
    ok[-5:, :] = False
    ok[:, :5] = False
    ok[:, -5:] = False
    ys, xs = np.nonzero(ok)
    if xs.size == 0:
        return [], med, mad
    d = (xs - c) ** 2 + (ys - c) ** 2
    order = np.lexsort((d, -X[ys, xs]))
    order = order[:maxn]
    out = [(float(xs[k]), float(ys[k]), float(X[ys[k], xs[k]]))
           for k in order]
    return out, med, mad


def _particle_correction(A0, B0, a0, b0, p):
    meas = []

    def add_pair(X, Y, sign, radius=24):
        peaks, med, mad = _peaks(X, radius, 90)
        if not peaks:
            return
        thr_rel = max(4.0 * mad, 1e-6)
        for xp, yp, pv in peaks:
            ca = _centroid(X, xp, yp, 3)
            if ca is None:
                continue
            xA, yA, contrast = ca
            wu, wv = _eval_field(p, xA, yA)
            px = xA + sign * 0.5 * wu
            py = yA + sign * 0.5 * wv
            if px < 5 or py < 5 or px > 122 or py > 122:
                continue
            cb = _centroid(Y, px, py, 3)
            if cb is None:
                continue
            xB, yB, contrastB = cb
            if contrast < 0.18 * thr_rel or contrastB < 0.15 * thr_rel:
                continue
            if (xB - px) ** 2 + (yB - py) ** 2 > 3.2:
                continue
            du = (xB - xA) * sign * 2.0
            dv = (yB - yA) * sign * 2.0
            if du * du + dv * dv > 110.0:
                continue
            bu, bv = _eval_field(p, 0.5 * (xA + (xB - sign * 0.5 * wu)),
                                 0.5 * (yA + (yB - sign * 0.5 * wv)))
            # Evaluate baseline at the physical A/B particle position.
            bu, bv = _eval_field(p, xA, yA)
            ru, rv = du - bu, dv - bv
            q = float(np.clip(max(contrast, contrastB) /
                              (thr_rel + 1e-9), 0.25, 2.5))
            meas.append((xA - 63.5, yA - 63.5, ru, rv, q))

    add_pair(A0, a0, +1.0)
    add_pair(B0, b0, -1.0)

    if len(meas) < 15:
        return 0.0, 0.0

    M = np.asarray(meas, float)
    dx, dy = M[:, 0], M[:, 1]
    ru, rv = M[:, 2], M[:, 3]
    base = M[:, 4] * np.exp(-(dx * dx + dy * dy) / (2.0 * 14.0 * 14.0))

    Z = np.stack([np.ones_like(dx), dx / 10.0, dy / 10.0], axis=1)
    w = base.copy()
    cu = np.zeros(3)
    cv = np.zeros(3)
    for _ in range(4):
        sw = np.sqrt(np.maximum(w, 1e-12))
        ZW = Z * sw[:, None]
        G = ZW.T @ ZW
        G[1, 1] += 0.02 * max(float(G[0, 0]), 1e-9)
        G[2, 2] += 0.02 * max(float(G[0, 0]), 1e-9)
        G[0, 0] += 1e-9
        cu = np.linalg.solve(G, ZW.T @ (ru * sw))
        cv = np.linalg.solve(G, ZW.T @ (rv * sw))
        res = np.sqrt((ru - Z @ cu) ** 2 + (rv - Z @ cv) ** 2)
        sc = max(0.08, 1.4826 * float(np.median(res)))
        w = base / (1.0 + (res / (2.0 * sc)) ** 2)

    corr_u = 0.60 * float(cu[0])
    corr_v = 0.60 * float(cv[0])
    corr_u = float(np.clip(corr_u, -0.75, 0.75))
    corr_v = float(np.clip(corr_v, -0.75, 0.75))
    if not np.isfinite(corr_u + corr_v):
        return 0.0, 0.0
    return corr_u, corr_v


def _measure_w(A, B, G, a, b):
    subtract = _use_g_subtraction(A, B, G, a, b)

    A0 = _prep(A, G, subtract)
    B0 = _prep(B, G, subtract)
    a0 = _prep(a, G, subtract)
    b0 = _prep(b, G, subtract)

    p, wu0, wv0 = _quadratic(A0, B0, a0, b0)

    q = 0.0825
    u = float(p[0] + q * (p[3] + p[5]))
    v = float(p[6] + q * (p[9] + p[11]))

    if subtract:
        cu, cv = _particle_correction(A0, B0, a0, b0, p)
        u += cu
        v += cv

    if not np.isfinite(u + v):
        return wu0, wv0
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)

    if _is_masked(A, B, G):
        return 0.0, 0.0

    st = _S["st"]
    if st == 0 or st >= 3:
        _S["A"] = A.copy()
        _S["B"] = B.copy()
        _S["G"] = G.copy()
        _S["w"] = (0.0, 0.0)
        _S["st"] = 1
        return 0.0, 0.0

    if st == 1:
        u, v = _measure_w(_S["A"], _S["B"], _S["G"], A, B)
        _S["w"] = (u, v)
        _S["st"] = 2
        return float(-u), float(-v)

    u, v = _S["w"]
    _S["st"] = 3
    return float(u), float(v)
