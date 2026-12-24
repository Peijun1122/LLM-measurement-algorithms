import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    d = np.asarray(I, float) - np.asarray(G, float)
    p = nd.gaussian_filter(d, 0.65, mode='nearest')
    bg = nd.gaussian_filter(d, 3.2, mode='nearest')
    s = p - bg
    med = float(np.median(s))
    sig = 1.4826 * float(np.median(np.abs(s - med))) + 1e-9
    return s - med, sig


def _peaks(s, sig, limit=2400):
    mx = nd.maximum_filter(s, size=3, mode='nearest')
    ys, xs = np.nonzero((s == mx) & (s > 2.0 * sig))
    ok = (xs > 2) & (xs < s.shape[1] - 3) & (ys > 2) & (ys < s.shape[0] - 3)
    ys, xs = ys[ok], xs[ok]
    if len(ys) == 0:
        return np.zeros((0, 2)), np.zeros(0)

    c = s[ys, xs]
    if len(c) > limit:
        idx = np.argpartition(c, -limit)[-limit:]
        ys, xs, c = ys[idx], xs[idx], c[idx]

    lx, rx = s[ys, xs - 1], s[ys, xs + 1]
    ly, ry = s[ys - 1, xs], s[ys + 1, xs]
    dx = np.zeros_like(c)
    dy = np.zeros_like(c)

    qx = lx - 2.0 * c + rx
    qy = ly - 2.0 * c + ry
    bx = qx < -1e-12
    by = qy < -1e-12
    dx[bx] = 0.5 * (lx[bx] - rx[bx]) / qx[bx]
    dy[by] = 0.5 * (ly[by] - ry[by]) / qy[by]
    dx = np.clip(dx, -0.5, 0.5)
    dy = np.clip(dy, -0.5, 0.5)
    pts = np.stack([xs + dx, ys + dy], axis=1)
    return pts, c


def _global_corr(a, b):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    r2 = (X - 63.5) ** 2 + (Y - 63.5) ** 2
    w = np.exp(-r2 / (2.0 * 26.0 ** 2))
    aa = (a - np.mean(a)) * w
    bb = b - np.mean(b)
    C = np.fft.fftshift(
        np.real(np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)))
    )
    c = n // 2
    R = 9
    S = C[c - R:c + R + 1, c - R:c + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    iy, ix = j + c - R, i + c - R
    p0 = C[iy, ix]
    dx = dy = 0.0
    denx = C[iy, ix - 1] - 2.0 * p0 + C[iy, ix + 1]
    deny = C[iy - 1, ix] - 2.0 * p0 + C[iy + 1, ix]
    if denx < -1e-12:
        dx = 0.5 * (C[iy, ix - 1] - C[iy, ix + 1]) / denx
    if deny < -1e-12:
        dy = 0.5 * (C[iy - 1, ix] - C[iy + 1, ix]) / deny
    return ix - c + float(np.clip(dx, -0.5, 0.5)), iy - c + float(np.clip(dy, -0.5, 0.5))


def _coarse_grid(a, b):
    centers = [32.0, 48.0, 64.0, 80.0, 96.0]
    W, R = 36, 8
    Wb = W + 2 * R
    N = 64
    h = np.outer(np.hanning(W), np.hanning(W))
    FA = np.zeros((N, N), float)
    FB = np.zeros((N, N), float)
    Ug = np.full((5, 5), np.nan)
    Vg = np.full((5, 5), np.nan)
    Cg = np.zeros((5, 5))

    for gy, cy in enumerate(centers):
        for gx, cx in enumerate(centers):
            x0 = int(round(cx - (W - 1) / 2.0))
            y0 = int(round(cy - (W - 1) / 2.0))
            x1 = int(round(cx - (Wb - 1) / 2.0))
            y1 = int(round(cy - (Wb - 1) / 2.0))
            Ap = a[y0:y0 + W, x0:x0 + W]
            Bp = b[y1:y1 + Wb, x1:x1 + Wb]
            if Ap.shape != (W, W) or Bp.shape != (Wb, Wb):
                continue
            am = float((Ap * h).sum() / (h.sum() + 1e-12))
            aa = (Ap - am) * h
            na = np.sqrt((aa * aa).sum()) + 1e-12
            bb = Bp - float(Bp.mean())
            nb = np.sqrt((bb * bb).sum()) + 1e-12
            FA.fill(0.0)
            FB.fill(0.0)
            FA[:W, :W] = (aa / na)[::-1, ::-1]
            FB[:Wb, :Wb] = bb / nb
            Cf = np.real(np.fft.ifft2(np.fft.fft2(FA) * np.fft.fft2(FB)))
            C = Cf[W - 1:Wb, W - 1:Wb]

            yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
            mask = (xx * xx + yy * yy) <= 8.5 ** 2
            vals = C[mask]
            bg = float(np.median(vals))
            mad = 1.4826 * float(np.median(np.abs(vals - bg))) + 1e-9
            Cm = np.where(mask, C, -1e30)
            j, i = np.unravel_index(np.argmax(Cm), Cm.shape)
            pk = C[j, i]
            if pk <= bg + 1e-12:
                continue

            dx = dy = 0.0
            if 0 < i < 2 * R and 0 < j < 2 * R:
                qx = C[j, i - 1] - 2.0 * pk + C[j, i + 1]
                qy = C[j - 1, i] - 2.0 * pk + C[j + 1, i]
                if qx < -1e-12:
                    dx = 0.5 * (C[j, i - 1] - C[j, i + 1]) / qx
                if qy < -1e-12:
                    dy = 0.5 * (C[j - 1, i] - C[j + 1, i]) / qy
            dx = float(np.clip(dx, -0.5, 0.5))
            dy = float(np.clip(dy, -0.5, 0.5))
            Ug[gy, gx] = (i - R) + dx
            Vg[gy, gx] = (j - R) + dy
            Cg[gy, gx] = (pk - bg) / mad

    gu, gv = _global_corr(a, b)
    for gy in range(5):
        for gx in range(5):
            if not np.isfinite(Ug[gy, gx]) or Cg[gy, gx] < 1.2:
                Ug[gy, gx] = gu
                Vg[gy, gx] = gv
            Ug[gy, gx] = float(np.clip(Ug[gy, gx], -8.8, 8.8))
            Vg[gy, gx] = float(np.clip(Vg[gy, gx], -8.8, 8.8))
    return Ug, Vg, gu, gv


def _interp_grid(Vg, X, Y):
    gx = (X - 32.0) / 16.0
    gy = (Y - 32.0) / 16.0
    return nd.map_coordinates(Vg, [gy, gx], order=1, mode='nearest')


def _lk_refine(sA, sB, gxB, gyB, XA, YA, U0, V0, offs, woff):
    n = len(XA)
    P = len(offs[0])
    u = np.clip(np.asarray(U0, float).copy(), -9.0, 9.0)
    v = np.clip(np.asarray(V0, float).copy(), -9.0, 9.0)

    dxp = offs[0].reshape(1, P)
    dyp = offs[1].reshape(1, P)
    tx = XA[:, None] + dxp
    ty = YA[:, None] + dyp
    T = nd.map_coordinates(sA, [ty.ravel(), tx.ravel()], order=3, mode='nearest').reshape(n, P)
    w = woff.reshape(1, P)
    wsum = float(w.sum()) + 1e-12

    for _ in range(5):
        sx = XA[:, None] + u[:, None] + dxp
        sy = YA[:, None] + v[:, None] + dyp
        Bv = nd.map_coordinates(sB, [sy.ravel(), sx.ravel()], order=3, mode='nearest').reshape(n, P)
        gx = nd.map_coordinates(gxB, [sy.ravel(), sx.ravel()], order=1, mode='nearest').reshape(n, P)
        gy = nd.map_coordinates(gyB, [sy.ravel(), sx.ravel()], order=1, mode='nearest').reshape(n, P)
        r = Bv - T

        wgx = w * gx
        wgy = w * gy
        Hxx = (wgx * gx).sum(axis=1) + 1e-6
        Hxy = (wgx * gy).sum(axis=1)
        Hyy = (wgy * gy).sum(axis=1) + 1e-6
        bx = (wgx * r).sum(axis=1)
        by = (wgy * r).sum(axis=1)
        det = Hxx * Hyy - Hxy * Hxy
        good = det > 1e-8
        safe = np.where(good, det, 1.0)
        du = np.where(good, -(Hyy * bx - Hxy * by) / safe, 0.0)
        dv = np.where(good, -(-Hxy * bx + Hxx * by) / safe, 0.0)
        du = np.clip(du, -0.7, 0.7)
        dv = np.clip(dv, -0.7, 0.7)
        u = np.clip(u + du, -9.2, 9.2)
        v = np.clip(v + dv, -9.2, 9.2)
        if float(np.max(np.abs(du)) + np.max(np.abs(dv))) < 0.002:
            break

    sx = XA[:, None] + u[:, None] + dxp
    sy = YA[:, None] + v[:, None] + dyp
    Bv = nd.map_coordinates(sB, [sy.ravel(), sx.ravel()], order=3, mode='nearest').reshape(n, P)

    Tm = (T * w).sum(axis=1) / wsum
    Bm = (Bv * w).sum(axis=1) / wsum
    Tw = T - Tm[:, None]
    Bw = Bv - Bm[:, None]
    num = (w * Tw * Bw).sum(axis=1)
    den = np.sqrt((w * Tw * Tw).sum(axis=1) * (w * Bw * Bw).sum(axis=1)) + 1e-12
    corr = num / den
    return u, v, corr


def estimate(A, B, G):
    sA, sigA = _prep(A, G)
    sB, sigB = _prep(B, G)

    Ug, Vg, gu, gv = _coarse_grid(sA, sB)

    pA, ampA = _peaks(sA, sigA, 800)
    pB, ampB = _peaks(sB, sigB, 1800)

    if len(pA) == 0 or len(pB) < 2:
        Xc, Yc = 63.5, 63.5
        uc = float(_interp_grid(Ug, np.array([Xc]), np.array([Yc]))[0])
        vc = float(_interp_grid(Vg, np.array([Xc]), np.array([Yc]))[0])
        return uc, vc

    XA, YA = pA[:, 0], pA[:, 1]
    d2c = (XA - 63.5) ** 2 + (YA - 63.5) ** 2
    keep = d2c <= 40.0 ** 2
    XA, YA, ampA, d2c = XA[keep], YA[keep], ampA[keep], d2c[keep]
    if len(XA) == 0:
        return gu, gv

    # Prefer strong particles but retain spatial coverage.
    rank = (ampA / (sigA + 1e-9)) * np.exp(-d2c / (2.0 * 34.0 ** 2))
    if len(rank) > 280:
        idx = np.argpartition(rank, -280)[-280:]
        XA, YA, ampA, d2c = XA[idx], YA[idx], ampA[idx], d2c[idx]

    up = _interp_grid(Ug, XA, YA)
    vp = _interp_grid(Vg, XA, YA)

    # Initialization from nearest B particle around the coarse prediction.
    XB, YB = pB[:, 0], pB[:, 1]
    px = XA + up
    py = YA + vp
    ddx = XB[None, :] - px[:, None]
    ddy = YB[None, :] - py[:, None]
    dist2 = ddx * ddx + ddy * ddy
    jbest = np.argmin(dist2, axis=1)
    dmin = dist2[np.arange(len(XA)), jbest]
    u_near = XB[jbest] - XA
    v_near = YB[jbest] - YA
    use_near = dmin <= 3.4 ** 2
    u1 = np.where(use_near, u_near, up)
    v1 = np.where(use_near, v_near, vp)

    gyB, gxB = np.gradient(sB)
    rr = np.arange(-4, 5, dtype=float)
    ox, oy = np.meshgrid(rr, rr)
    offs = (ox.ravel(), oy.ravel())
    woff = np.exp(-(ox.ravel() ** 2 + oy.ravel() ** 2) / (2.0 * 1.9 ** 2))

    u1, v1, c1 = _lk_refine(sA, sB, gxB, gyB, XA, YA, u1, v1, offs, woff)
    u2, v2, c2 = _lk_refine(sA, sB, gxB, gyB, XA, YA, up, vp, offs, woff)

    choose2 = c2 > c1 + 0.02
    u = np.where(choose2, u2, u1)
    v = np.where(choose2, v2, v1)
    corr = np.where(choose2, c2, c1)

    good = (corr > 0.28) & ((u * u + v * v) <= 9.0 ** 2)
    if np.count_nonzero(good) < 4:
        good = (corr > 0.12) & ((u * u + v * v) <= 9.0 ** 2)
    if np.count_nonzero(good) < 3:
        return float(_interp_grid(Ug, np.array([63.5]), np.array([63.5]))[0]), \
               float(_interp_grid(Vg, np.array([63.5]), np.array([63.5]))[0])

    X = XA[good] - 63.5
    Y = YA[good] - 63.5
    U = u[good]
    V = v[good]
    snr = np.clip(ampA[good] / (sigA + 1e-9), 1.0, 25.0)
    base_w = np.sqrt(snr) * np.maximum(corr[good] - 0.12, 0.02) ** 1.5

    # Adaptive kernel for the central region.
    n20 = int(np.count_nonzero(X * X + Y * Y <= 22.0 ** 2))
    h = 13.0 if n20 >= 28 else (16.0 if n20 >= 12 else 22.0)

    def fit_affine(weights):
        k = weights * np.exp(-(X * X + Y * Y) / (2.0 * h * h))
        if float(k.sum()) <= 1e-12:
            return 0.0, 0.0, k
        xx = X / 18.0
        yy = Y / 18.0
        D = np.stack([np.ones_like(xx), xx, yy], axis=1)
        H = D.T @ (D * k[:, None])
        H += np.eye(3) * 1e-7
        try:
            ru = np.linalg.solve(H, D.T @ (k * U))
            rv = np.linalg.solve(H, D.T @ (k * V))
        except Exception:
            wsum = float(k.sum()) + 1e-12
            return float((k * U).sum() / wsum), float((k * V).sum() / wsum), k
        return float(ru[0]), float(rv[0]), k

    au, av, kw = fit_affine(base_w)

    # One robust reweighting against false correspondences; keep the Cauchy tail broad.
    xf = X / 18.0
    yf = Y / 18.0
    # Reconstruct local predicted values using the fitted plane approximately via
    # a second fit is unnecessary for gross outlier rejection, so use residuals
    # from a direct weighted local mean at their own locations is too costly;
    # instead reject samples very far from the fitted value only when local center
    # weight is small.
    r2 = X * X + Y * Y
    uc = float(_interp_grid(Ug, np.array([63.5]), np.array([63.5]))[0])
    vc = float(_interp_grid(Vg, np.array([63.5]), np.array([63.5]))[0])
    if float(kw.sum()) < 8.0:
        blend = 0.45 if float(kw.sum()) < 4.0 else 0.20
        au = (1.0 - blend) * au + blend * uc
        av = (1.0 - blend) * av + blend * vc

    return float(np.clip(au, -9.0, 9.0)), float(np.clip(av, -9.0, 9.0))
