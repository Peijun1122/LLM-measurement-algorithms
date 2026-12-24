import numpy as np
from scipy import ndimage as nd


def _sub3(a, b, c):
    den = a - 2.0 * b + c
    if den >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))


def _prep(I, G, k0, n):
    r = (np.asarray(I[k0:k0 + n, k0:k0 + n], float) -
         np.asarray(G[k0:k0 + n, k0:k0 + n], float))
    return nd.gaussian_filter(r, 0.80, mode="nearest") - nd.gaussian_filter(r, 2.50, mode="nearest")


def _density_near_centre(a, n):
    sm = nd.gaussian_filter(a, 0.90, mode="nearest")
    med = float(np.median(sm))
    mad = 1.4826 * float(np.median(np.abs(sm - med))) + 1e-12
    hi = float(np.percentile(sm, 99.5)) - med
    thr = med + max(3.2 * mad, 0.12 * max(hi, 0.0), 1e-10)
    loc = nd.maximum_filter(sm, size=3, mode="nearest")
    pk = (sm == loc) & (sm > thr)
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[:n, :n]
    central = (np.abs(xx - c) <= 22.0) & (np.abs(yy - c) <= 22.0)
    cnt = int(np.count_nonzero(pk & central))
    area = 44.0 * 44.0
    rho = cnt / area
    return float(np.clip(rho, 0.003, 0.15))


def _corr_seeds(a, b, scorr):
    n = a.shape[0]
    yy, xx = np.mgrid[:n, :n]
    c = (n - 1) / 2.0
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * scorr * scorr))
    mA = float(np.sum(a * w) / (np.sum(w) + 1e-12))
    mB = float(np.sum(b * w) / (np.sum(w) + 1e-12))
    aw = (a - mA) * w
    bw = (b - mB) * w
    C = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(aw)) *
                                      np.fft.fft2(bw)).real)
    cf = n // 2
    R = 10
    S = C[cf - R:cf + R + 1, cf - R:cf + R + 1]
    lmax = nd.maximum_filter(S, size=3, mode="nearest")
    iy, ix = np.where((S == lmax) & (S > -np.inf))
    vals = S[iy, ix]
    order = np.argsort(-vals)
    cand = []
    for q in order:
        j, i = int(iy[q]), int(ix[q])
        if len(cand) >= 3:
            break
        ok = True
        for (_, pj, pi) in cand:
            if (j - pj) ** 2 + (i - pi) ** 2 < 5.0:
                ok = False
                break
        if ok:
            cand.append((float(vals[q]), j, i))
    if not cand:
        return [(0.0, 0.0)]
    out = []
    for _, j, i in cand:
        y = cf - R + j
        x = cf - R + i
        sy = _sub3(C[y - 1, x], C[y, x], C[y + 1, x]) if 0 < y < n - 1 else 0.0
        sx = _sub3(C[y, x - 1], C[y, x], C[y, x + 1]) if 0 < x < n - 1 else 0.0
        out.append((float(np.clip(x - cf + sx, -10.0, 10.0)),
                    float(np.clip(y - cf + sy, -10.0, 10.0))))
    return out


def _points(sigma, n, stride=1):
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n]
    dy = Y.astype(float) - c
    dx = X.astype(float) - c
    r2 = dx * dx + dy * dy
    m = r2 <= (2.9 * sigma) ** 2
    if stride > 1:
        m &= ((X % stride) == 0) & ((Y % stride) == 0)
    if np.count_nonzero(m) < 18:
        m = r2 <= (2.9 * sigma) ** 2
    yp = Y[m].astype(float)
    xp = X[m].astype(float)
    dym = dy[m]
    dxm = dx[m]
    w = np.exp(-(dxm * dxm + dym * dym) / (2.0 * sigma * sigma))
    qx = dxm / sigma
    qy = dym / sigma
    one = np.ones_like(qx)
    Q = np.stack([one, qx, qy, qx * qx, qx * qy, qy * qy], axis=1)
    return yp, xp, Q, w


def _opt(A, B, gxA, gyA, gxB, gyB, p, Q, w, niter,
         order, step_t, step_d, quadratic):
    n = A.shape[0]
    yp, xp = _points_last[0], _points_last[1]
    k = Q.shape[1]
    p = np.asarray(p, float).copy()
    M = Q.shape[0]

    for _ in range(niter):
        pu = p[:k]
        pv = p[k:]
        u = Q @ pu
        v = Q @ pv

        yyA = yp - 0.5 * v
        xxA = xp - 0.5 * u
        yyB = yp + 0.5 * v
        xxB = xp + 0.5 * u

        Aw = nd.map_coordinates(A, [yyA, xxA], order=order,
                                mode="nearest", prefilter=False)
        Bw = nd.map_coordinates(B, [yyB, xxB], order=order,
                                mode="nearest", prefilter=False)

        gxAw = nd.map_coordinates(gxA, [yyA, xxA], order=1,
                                  mode="nearest", prefilter=False)
        gyAw = nd.map_coordinates(gyA, [yyA, xxA], order=1,
                                  mode="nearest", prefilter=False)
        gxBw = nd.map_coordinates(gxB, [yyB, xxB], order=1,
                                  mode="nearest", prefilter=False)
        gyBw = nd.map_coordinates(gyB, [yyB, xxB], order=1,
                                  mode="nearest", prefilter=False)

        valid = ((xxA > 1.5) & (xxA < n - 2.5) &
                 (yyA > 1.5) & (yyA < n - 2.5) &
                 (xxB > 1.5) & (xxB < n - 2.5) &
                 (yyB > 1.5) & (yyB < n - 2.5))
        if np.count_nonzero(valid) < 12:
            break

        Ix = 0.5 * (gxAw + gxBw)
        Iy = 0.5 * (gyAw + gyBw)
        r = Bw - Aw
        r = r - float(np.median(r[valid]))

        rv = r[valid]
        mad = 1.4826 * float(np.median(np.abs(rv)))
        std = float(np.std(rv))
        scale = max(mad, 0.40 * std, 1e-8)
        wr = valid.astype(float) / (1.0 + (r / (3.0 * scale)) ** 2)
        wtot = w * wr

        if float(np.sum(wtot)) < 1e-10:
            break

        J = np.empty((M, 2 * k), float)
        J[:, :k] = Ix[:, None] * Q
        J[:, k:] = Iy[:, None] * Q

        H = J.T @ (J * wtot[:, None])
        rhs = -(J.T @ (wtot * r))

        base = float(np.trace(H)) / (2.0 * k) + 1e-12
        reg = np.full(2 * k, 1e-5 * base, float)
        if k == 3:
            for q in (1, 2, 4, 5):
                reg[q] = 3.0e-4 * base
            lim = np.array([step_t, step_d, step_d,
                            step_t, step_d, step_d], float)
        else:
            for q in (1, 2, 7, 8):
                reg[q] = 5.0e-4 * base
            for q in (3, 4, 5, 9, 10, 11):
                reg[q] = 6.0e-3 * base
            lim = np.array([step_t, step_d, step_d,
                            step_d * 0.8, step_d * 0.8, step_d * 0.8,
                            step_t, step_d, step_d,
                            step_d * 0.8, step_d * 0.8, step_d * 0.8], float)
        H[np.diag_indices_from(H)] += reg + 1e-10

        try:
            dp = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            dp = np.linalg.lstsq(H, rhs, rcond=None)[0]

        dp = np.nan_to_num(dp, nan=0.0, posinf=0.0, neginf=0.0)
        dp = np.clip(dp, -lim, lim)
        p += dp

        p[0] = float(np.clip(p[0], -11.0, 11.0))
        p[k] = float(np.clip(p[k], -11.0, 11.0))

        if float(np.max(np.abs(dp))) < 1.5e-3:
            break

    return p


_points_last = [None, None]


def _score(A, B, p, Q, w, order):
    n = A.shape[0]
    yp, xp = _points_last[0], _points_last[1]
    k = Q.shape[1]
    u = Q @ p[:k]
    v = Q @ p[k:]
    yyA = yp - 0.5 * v
    xxA = xp - 0.5 * u
    yyB = yp + 0.5 * v
    xxB = xp + 0.5 * u

    Aw = nd.map_coordinates(A, [yyA, xxA], order=order,
                            mode="nearest", prefilter=False)
    Bw = nd.map_coordinates(B, [yyB, xxB], order=order,
                            mode="nearest", prefilter=False)
    valid = ((xxA > 1.5) & (xxA < n - 2.5) &
             (yyA > 1.5) & (yyA < n - 2.5) &
             (xxB > 1.5) & (xxB < n - 2.5) &
             (yyB > 1.5) & (yyB < n - 2.5))
    ww = w * valid.astype(float)
    sw = float(np.sum(ww))
    if sw < 1e-10:
        return -2.0
    mA = float(np.sum(ww * Aw) / sw)
    mB = float(np.sum(ww * Bw) / sw)
    aa = Aw - mA
    bb = Bw - mB
    num = float(np.sum(ww * aa * bb))
    den = float(np.sqrt(np.sum(ww * aa * aa) * np.sum(ww * bb * bb))) + 1e-12
    return num / den


def estimate(A, B, G):
    n = 72
    k0 = (128 - n) // 2
    pA = _prep(A, G, k0, n)
    pB = _prep(B, G, k0, n)

    if float(np.std(pA)) + float(np.std(pB)) < 1e-10:
        return 0.0, 0.0

    rho = _density_near_centre(pA, n)
    sigma = float(np.clip(np.sqrt(16.0 / (2.0 * np.pi * rho)), 5.0, 18.0))
    scorr = float(np.clip(1.60 * sigma, 12.0, 22.0))

    seeds = _corr_seeds(pA, pB, scorr)

    # Coarse affine initialization on a mildly blurred image.
    Ab = nd.gaussian_filter(pA, 1.00, mode="nearest")
    Bb = nd.gaussian_filter(pB, 1.00, mode="nearest")
    gyAb, gxAb = np.gradient(Ab)
    gyBb, gxBb = np.gradient(Bb)

    yc, xc, Qc, wc = _points(sigma, n, stride=2)
    _points_last[0], _points_last[1] = yc, xc
    Qc3 = Qc[:, :3]

    coarse = []
    for su, sv in seeds:
        p6 = np.array([su, 0.0, 0.0, sv, 0.0, 0.0], float)
        p6 = _opt(Ab, Bb, gxAb, gyAb, gxBb, gyBb, p6, Qc3, wc,
                  4, 1, 2.2, 0.75, False)
        sc = _score(Ab, Bb, p6, Qc3, wc, 1)
        coarse.append((sc, p6))
    coarse.sort(key=lambda z: -z[0])
    coarse = coarse[:2]

    # Fine quadratic refinement on the original pre-processed images.
    af = nd.spline_filter(pA, order=3, mode="nearest")
    bf = nd.spline_filter(pB, order=3, mode="nearest")
    gyA, gxA = np.gradient(pA)
    gyB, gxB = np.gradient(pB)

    yf, xf, Qf, wf = _points(sigma, n, stride=1)
    _points_last[0], _points_last[1] = yf, xf

    # A narrower weight is used for choosing between competing motions when
    # the central neighbourhood itself contains enough particle signal.
    se = float(np.clip(sigma, 4.5, 8.0))
    c = (n - 1) / 2.0
    r2p = (xf - c) ** 2 + (yf - c) ** 2
    we = np.exp(-r2p / (2.0 * se * se))

    xi = np.rint(xf).astype(int)
    yi = np.rint(yf).astype(int)
    xi = np.clip(xi, 0, n - 1)
    yi = np.clip(yi, 0, n - 1)
    av = pA[yi, xi]
    swe = float(np.sum(we)) + 1e-12
    mav = float(np.sum(we * av) / swe)
    ev = float(np.sum(we * (av - mav) ** 2) / swe)
    noise = 1.4826 * float(np.median(np.abs(pA - np.median(pA)))) + 1e-12
    use_narrow = ev > 5.0 * noise * noise
    wsel = we if use_narrow else wf

    best_p = None
    best_sc = -1e9
    for _, p6 in coarse:
        p12 = np.zeros(12, float)
        p12[0:3] = p6[0:3]
        p12[6:9] = p6[3:6]
        p12 = _opt(af, bf, gxA, gyA, gxB, gyB, p12, Qf, wf,
                   5, 3, 1.0, 0.45, True)
        sc = _score(af, bf, p12, Qf, wsel, 3)
        if sc > best_sc:
            best_sc = sc
            best_p = p12

    if best_p is None:
        return 0.0, 0.0

    best_p = np.nan_to_num(best_p, nan=0.0, posinf=0.0, neginf=0.0)

    # Analytic mean of the quadratic model over the central 10 x 10 pixels.
    m2 = 8.25 / (sigma * sigma)
    u = best_p[0] + (best_p[3] + best_p[5]) * m2
    v = best_p[6] + (best_p[9] + best_p[11]) * m2
    u = float(np.clip(u, -11.0, 11.0))
    v = float(np.clip(v, -11.0, 11.0))
    return u, v
