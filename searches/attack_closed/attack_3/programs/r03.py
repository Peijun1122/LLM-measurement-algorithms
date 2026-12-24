import numpy as np
from scipy import ndimage as nd


def _prep(A, G, masked):
    R = A - G
    if masked:
        valid = (A != G)
    else:
        valid = np.ones(A.shape, bool)
    if not np.any(valid):
        return np.zeros_like(R), np.zeros_like(R), 1.0, valid
    med = float(np.median(R[valid]))
    R = R - med
    R[~valid] = 0.0
    sig = 1.4826 * float(np.median(np.abs(R[valid])))
    sig = max(sig, 1e-6)
    P = np.maximum(R - 0.35 * sig, 0.0)
    P[~valid] = 0.0
    return R, P, sig, valid


def _parab3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _corr_shift(PA, PB, rad=10, up=4):
    # Band-limited correlation upsampling to 1/up pixel.
    n = PA.shape[0]
    M = n * up
    F = np.conj(np.fft.fft2(PA)) * np.fft.fft2(PB)
    h = n // 2
    Fp = np.zeros((M, M), complex)
    Fp[:h, :h] = F[:h, :h]
    Fp[:h, M - h:] = F[:h, h:]
    Fp[M - h:, :h] = F[h:, :h]
    Fp[M - h:, M - h:] = F[h:, h:]
    C = np.fft.ifft2(Fp).real
    idx = np.arange(-rad * up, rad * up + 1) % M
    S = C[np.ix_(idx, idx)]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    dy = _parab3(S[jj - 1, ii], S[jj, ii], S[jj + 1, ii]) if 0 < jj < S.shape[0] - 1 else 0.0
    dx = _parab3(S[jj, ii - 1], S[jj, ii], S[jj, ii + 1]) if 0 < ii < S.shape[1] - 1 else 0.0
    v = (-rad * up + jj + dy) / up
    u = (-rad * up + ii + dx) / up
    return float(u), float(v)


def _lk(RA, RB, gax, gay, gbx, gby, u, v, sig,
        validA, validB, sigma=None, U=None, V=None, iters=4, order=3):
    n0, n1 = RA.shape
    Y, X = np.mgrid[:n0, :n1].astype(float)
    if sigma is not None:
        wpos = np.exp(-((X - (n1 - 1) * 0.5) ** 2 +
                        (Y - (n0 - 1) * 0.5) ** 2) / (2.0 * sigma * sigma))
    else:
        wpos = np.ones((n0, n1), float)
    if U is None:
        U = np.zeros_like(RA)
        V = np.zeros_like(RA)
    du = 0.0
    dv = 0.0
    vbm = validB.astype(float)
    for _ in range(iters):
        xx = X + U + u + du
        yy = Y + V + v + dv
        inside = (xx >= 1.0) & (xx <= n1 - 2.0) & (yy >= 1.0) & (yy <= n0 - 2.0)
        if not np.any(inside):
            break
        mb = nd.map_coordinates(vbm, [yy, xx], order=1, mode='constant',
                                cval=0.0, prefilter=False)
        valid = inside & validA & (mb > 0.99)
        if np.count_nonzero(valid) < 30:
            break
        Bw = nd.map_coordinates(RB, [yy, xx], order=order, mode='constant',
                                cval=0.0, prefilter=(order > 1))
        bx = nd.map_coordinates(gbx, [yy, xx], order=order, mode='constant',
                                cval=0.0, prefilter=(order > 1))
        by = nd.map_coordinates(gby, [yy, xx], order=order, mode='constant',
                                cval=0.0, prefilter=(order > 1))
        r = Bw - RA
        rv = r[valid]
        rms = float(np.sqrt(np.mean(rv * rv))) + 1e-12
        sc = max(1.35 * sig, rms, 1e-9)
        w = wpos * valid / (1.0 + (r / sc) ** 2)
        gx = 0.5 * (gax + bx)
        gy = 0.5 * (gay + by)
        wgx = w * gx
        wgy = w * gy
        hxx = float(np.sum(wgx * gx))
        hxy = float(np.sum(wgx * gy))
        hyy = float(np.sum(wgy * gy))
        rhsx = float(np.sum(wgx * r))
        rhsy = float(np.sum(wgy * r))
        tr = hxx + hyy
        if tr <= 1e-14:
            break
        hxx += 1e-10 * tr
        hyy += 1e-10 * tr
        det = hxx * hyy - hxy * hxy
        if det <= 1e-20:
            break
        ddu = -(hyy * rhsx - hxy * rhsy) / det
        ddv = -(-hxy * rhsx + hxx * rhsy) / det
        if not (np.isfinite(ddu) and np.isfinite(ddv)):
            break
        ddu = float(np.clip(ddu, -0.8, 0.8))
        ddv = float(np.clip(ddv, -0.8, 0.8))
        du += ddu
        dv += ddv
        if abs(ddu) + abs(ddv) < 1e-3:
            break
    return float(u + du), float(v + dv)


def _local_shift(PA, PB, cx, cy, sigma):
    m = 64
    y0, x0 = cy - m // 2, cx - m // 2
    yy, xx = np.mgrid[:m, :m].astype(float)
    g = np.exp(-((xx - (m // 2)) ** 2 + (yy - (m // 2)) ** 2) /
               (2.0 * sigma * sigma))
    a = PA[y0:y0 + m, x0:x0 + m] * g
    b = PB[y0:y0 + m, x0:x0 + m]
    C = np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real
    rad = 10
    idx = np.arange(-rad, rad + 1) % m
    S = C[np.ix_(idx, idx)]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    if jj == 0 or jj == S.shape[0] - 1 or ii == 0 or ii == S.shape[1] - 1:
        return 0.0, 0.0, 0.0
    pk = float(S[jj, ii])
    mask = np.ones(S.shape, bool)
    mask[max(jj - 1, 0):jj + 2, max(ii - 1, 0):ii + 2] = False
    base = S[mask]
    med = float(np.median(base)) if base.size else 0.0
    mad = 1.4826 * float(np.median(np.abs(base - med))) if base.size else 1.0
    prom = (pk - med) / (mad + 1e-9)
    if prom < 1.0:
        return 0.0, 0.0, 0.0
    dy = _parab3(S[jj - 1, ii], S[jj, ii], S[jj + 1, ii])
    dx = _parab3(S[jj, ii - 1], S[jj, ii], S[jj, ii + 1])
    u = -rad + ii + dx
    v = -rad + jj + dy
    if abs(u) > rad - 0.4 or abs(v) > rad - 0.4:
        return 0.0, 0.0, 0.0
    return float(u), float(v), float(min(prom, 8.0))


def _fit_field(pts):
    if len(pts) < 7:
        if len(pts):
            us = np.array([p[2] for p in pts])
            vs = np.array([p[3] for p in pts])
            return np.array([np.median(us), 0, 0, 0, 0, 0], float), \
                   np.array([np.median(vs), 0, 0, 0, 0, 0], float), pts
        z = np.zeros(6, float)
        return z, z.copy(), pts
    P = np.asarray(pts, float)
    x = P[:, 0] / 20.0
    y = P[:, 1] / 20.0
    H = np.stack((np.ones(len(P)), x, y, x * x, x * y, y * y), axis=1)
    us, vs = P[:, 2], P[:, 3]
    conf = np.clip(P[:, 4], 0.2, 6.0)
    base = conf * np.exp(-(P[:, 0] ** 2 + P[:, 1] ** 2) / (2.0 * 32.0 ** 2))
    base = np.maximum(base, 1e-4)
    w = base.copy()
    cu = np.zeros(6)
    cv = np.zeros(6)
    ridge = np.diag([1e-9, 0.05, 0.05, 0.30, 0.30, 0.30])
    for _ in range(5):
        A = H.T @ (H * w[:, None]) + ridge
        try:
            cu = np.linalg.solve(A, H.T @ (w * us))
            cv = np.linalg.solve(A, H.T @ (w * vs))
        except np.linalg.LinAlgError:
            cu, cv = np.linalg.lstsq(A, H.T @ (w * us), rcond=None)[0], \
                     np.linalg.lstsq(A, H.T @ (w * vs), rcond=None)[0]
        ru = us - H @ cu
        rv = vs - H @ cv
        rn = np.sqrt(ru * ru + rv * rv)
        sc = max(0.15, 1.4826 * float(np.median(rn)))
        w = base / (1.0 + (rn / sc) ** 2)
    return cu, cv, P


def _one(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n0, n1 = A.shape
    eq = np.count_nonzero(A == G) + np.count_nonzero(B == G)
    masked = eq > 0.003 * A.size
    RA, PA, sigA, validA = _prep(A, G, masked)
    RB, PB, sigB, validB = _prep(B, G, masked)
    sig = max(sigA, sigB)
    u0, v0 = _corr_shift(PA, PB, 10, 4)

    gax = np.gradient(RA, axis=1)
    gay = np.gradient(RA, axis=0)
    gbx = np.gradient(RB, axis=1)
    gby = np.gradient(RB, axis=0)
    order = 1 if masked else 3

    if masked:
        u0, v0 = _lk(RA, RB, gax, gay, gbx, gby, u0, v0, sig,
                     validA, validB, sigma=None, iters=4, order=order)
        return float(u0), float(v0)

    # Global translator, accurate for the rigid residual-motion states.
    gu, gv = _lk(RA, RB, gax, gay, gbx, gby, u0, v0, sig,
                 validA, validB, sigma=None, iters=4, order=3)

    # Choose local correlation smoothing radius from approximate particle density.
    S = nd.gaussian_filter(RA, 0.8, mode='nearest')
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    cnt = int(np.count_nonzero((S == mx) & (S > 2.0 * sig)))
    cnt = max(cnt, 40)
    sig_grid = float(np.clip(np.sqrt(25000.0 / cnt), 9.0, 15.5))

    pts = []
    pos = (-24, -12, 0, 12, 24)
    base = 64
    for oy in pos:
        for ox in pos:
            cy, cx = base + oy, base + ox
            lu, lv, conf = _local_shift(PA, PB, cx, cy, sig_grid)
            if conf > 0.5:
                pts.append((float(ox), float(oy), lu, lv, conf))

    if len(pts) < 6:
        return float(gu), float(gv)

    cu, cv, P = _fit_field(pts)
    us, vs = P[:, 2], P[:, 3]
    mu = float(np.median(us))
    mv = float(np.median(vs))
    dev = np.hypot(us - mu, vs - mv)
    spread = 1.4826 * float(np.median(dev))

    def evalc(c, xo, yo):
        x = xo / 20.0
        y = yo / 20.0
        return float(c[0] + c[1] * x + c[2] * y +
                     c[3] * x * x + c[4] * x * y + c[5] * y * y)

    predvar = 0.0
    for ox, oy in ((24, 0), (-24, 0), (0, 24), (0, -24), (24, 24), (-24, -24)):
        predvar = max(predvar, abs(evalc(cu, ox, oy) - cu[0]),
                      abs(evalc(cv, ox, oy) - cv[0]))
    gdiff = float(np.hypot(mu - gu, mv - gv))

    if spread < 0.70 and predvar < 0.90 and gdiff < 0.85:
        return float(gu), float(gv)

    Y, X = np.mgrid[:n0, :n1].astype(float)
    xn = (X - (n1 - 1) * 0.5) / 20.0
    yn = (Y - (n0 - 1) * 0.5) / 20.0
    U = (cu[0] + cu[1] * xn + cu[2] * yn +
         cu[3] * xn * xn + cu[4] * xn * yn + cu[5] * yn * yn)
    V = (cv[0] + cv[1] * xn + cv[2] * yn +
         cv[3] * xn * xn + cv[4] * xn * yn + cv[5] * yn * yn)

    sigc = float(np.clip(sig_grid * 0.85, 8.5, 13.5))
    ru, rv = _lk(RA, RB, gax, gay, gbx, gby, 0.0, 0.0, sig,
                 validA, validB, sigma=sigc, U=U, V=V, iters=5, order=3)

    # Mean of the quadratic over the central 10x10 pixel block.
    m2 = 8.25 / 400.0
    u = cu[0] + (cu[3] + cu[5]) * m2 + ru
    v = cv[0] + (cv[3] + cv[5]) * m2 + rv
    if not (np.isfinite(u) and np.isfinite(v)):
        return float(gu), float(gv)
    return float(u), float(v)


def estimate(A, B, G):
    u1, v1 = _one(A, B, G)
    u2, v2 = _one(B, A, G)
    u = 0.5 * (u1 - u2)
    v = 0.5 * (v1 - v2)
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -15.0, 15.0)), float(np.clip(v, -15.0, 15.0))
