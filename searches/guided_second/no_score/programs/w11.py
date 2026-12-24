import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)
    n = A.shape[0]

    # Background subtraction plus removal of residual low-frequency illumination.
    P = A - G
    Q = B - G
    P = P - nd.gaussian_filter(P, 5.0)
    Q = Q - nd.gaussian_filter(Q, 5.0)

    # Robust estimates of noise and particle contrast.
    med = np.median(P)
    dev = np.abs(P - med)
    noise = 1.4826 * np.median(dev) + 1e-9
    contrast = np.percentile(P, 99.5) - med
    snr = float(contrast / noise)

    if snr < 3.5:
        sg_fin = 1.05
    elif snr < 8.0:
        sg_fin = 0.85
    else:
        sg_fin = 0.65

    # Estimate local particle density to adapt the spatial support.
    tmp = nd.gaussian_filter(P, 1.0)
    nt = 1.4826 * np.median(np.abs(tmp - np.median(tmp))) + 1e-9
    mx = nd.maximum_filter(tmp, size=3, mode='nearest')
    cnt = np.count_nonzero((tmp == mx) & (tmp > 3.0 * nt))
    dens = cnt / float(n * n)
    s_loc = float(np.clip(np.sqrt(15.0 / (2.0 * np.pi * max(dens, 1e-4))),
                          8.5, 16.5))

    sg1 = max(1.4, 1.55 * sg_fin)
    sg2 = max(0.85, 1.15 * sg_fin)
    sg3 = sg_fin

    c = (n - 1) / 2.0
    Y, X = np.mgrid[0:n, 0:n].astype(float)
    S = 16.0
    Xc = (X - c) / S
    Yc = (Y - c) / S
    X2 = Xc * Xc
    XY = Xc * Yc
    Y2 = Yc * Yc
    r2 = (X - c) ** 2 + (Y - c) ** 2

    Xf = Xc.ravel()
    Yf = Yc.ravel()
    X2f = X2.ravel()
    XYf = XY.ravel()
    Y2f = Y2.ravel()
    N = n * n

    def weight(s):
        return np.exp(-r2 / (2.0 * s * s)).ravel()

    def uv(p, nb):
        if nb == 3:
            U = p[0] + p[1] * Xc + p[2] * Yc
            V = p[3] + p[4] * Xc + p[5] * Yc
        else:
            U = (p[0] + p[1] * Xc + p[2] * Yc +
                 p[3] * X2 + p[4] * XY + p[5] * Y2)
            V = (p[6] + p[7] * Xc + p[8] * Yc +
                 p[9] * X2 + p[10] * XY + p[11] * Y2)
        return U, V

    def run_lk(a, b, ax, ay, w0f, p, nb, niter, interp_order, qclip):
        p = np.array(p, dtype=float)
        wmax = float(w0f.max()) + 1e-12
        for it in range(niter):
            U, V = uv(p, nb)
            xx = X + U
            yy = Y + V
            bw = nd.map_coordinates(b, [yy, xx], order=interp_order,
                                    mode='nearest')
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)
            r = bw - a

            valid = (xx >= 0.0) & (xx <= n - 1.0) & (yy >= 0.0) & (yy <= n - 1.0)
            wf0 = w0f * valid.ravel()
            sw = float(wf0.sum()) + 1e-12
            rf = r.ravel()
            rms = float(np.sqrt((wf0 * rf * rf).sum() / sw))
            if rms < 1e-12:
                break

            if it == 0:
                sc = rms
            else:
                sel = wf0 > (0.02 * wmax)
                if np.count_nonzero(sel) > 100:
                    vals = rf[sel]
                    mm = np.median(vals)
                    mad = 1.4826 * np.median(np.abs(vals - mm))
                else:
                    mad = rms
                sc = max(float(mad), 0.18 * rms, 1e-9)

            qq = rf / (2.0 * sc)
            rob = 1.0 / (1.0 + qq * qq)
            w = wf0 * rob

            gxf = gx.ravel()
            gyf = gy.ravel()
            if nb == 3:
                J = np.empty((N, 6), dtype=float)
                J[:, 0] = gxf
                J[:, 1] = gxf * Xf
                J[:, 2] = gxf * Yf
                J[:, 3] = gyf
                J[:, 4] = gyf * Xf
                J[:, 5] = gyf * Yf
            else:
                J = np.empty((N, 12), dtype=float)
                J[:, 0] = gxf
                J[:, 1] = gxf * Xf
                J[:, 2] = gxf * Yf
                J[:, 3] = gxf * X2f
                J[:, 4] = gxf * XYf
                J[:, 5] = gxf * Y2f
                J[:, 6] = gyf
                J[:, 7] = gyf * Xf
                J[:, 8] = gyf * Yf
                J[:, 9] = gyf * X2f
                J[:, 10] = gyf * XYf
                J[:, 11] = gyf * Y2f

            H = J.T @ (J * w[:, None])
            rhs = J.T @ (w * rf)
            tr = float(np.trace(H)) / J.shape[1]
            pen = 1e-4 * tr + 1e-12
            H = H + np.eye(J.shape[1]) * pen
            if nb == 6:
                qpen = 7e-4 * tr + 1e-12
                for k in (3, 4, 5, 9, 10, 11):
                    H[k, k] += qpen

            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                dp = -np.linalg.lstsq(H, rhs, rcond=None)[0]

            if nb == 3:
                dp[0] = np.clip(dp[0], -1.0, 1.0)
                dp[3] = np.clip(dp[3], -1.0, 1.0)
                dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.5, 0.5)
            else:
                dp[0] = np.clip(dp[0], -1.0, 1.0)
                dp[6] = np.clip(dp[6], -1.0, 1.0)
                dp[[1, 2, 7, 8]] = np.clip(dp[[1, 2, 7, 8]], -0.5, 0.5)
                dp[[3, 4, 5, 9, 10, 11]] = np.clip(
                    dp[[3, 4, 5, 9, 10, 11]], -qclip, qclip)

            p = p + dp
            if np.max(np.abs(dp)) < 0.0015:
                break
        return p

    def ncc_score(p, nb, a, b, wf):
        U, V = uv(p, nb)
        xx = X + U
        yy = Y + V
        bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
        valid = (xx >= 0.0) & (xx <= n - 1.0) & (yy >= 0.0) & (yy <= n - 1.0)
        w = wf * valid.ravel()
        sw = float(w.sum()) + 1e-12
        av = a.ravel()
        bv = bw.ravel()
        am = float((w * av).sum() / sw)
        bm = float((w * bv).sum() / sw)
        aa = av - am
        bb = bv - bm
        den = float(np.sqrt((w * aa * aa).sum() * (w * bb * bb).sum())) + 1e-12
        return float((w * aa * bb).sum() / den)

    # Coarse translation from weighted cross-correlation.
    sg_corr = min(1.0, max(0.8, sg_fin))
    Ps = nd.gaussian_filter(P, sg_corr)
    Qs = nd.gaussian_filter(Q, sg_corr)
    s_corr = float(np.clip(s_loc + 2.0, 11.0, 18.0))
    wc2 = np.exp(-r2 / (2.0 * s_corr * s_corr))
    Aw = Ps * wc2
    C = np.fft.ifft2(np.conj(np.fft.fft2(Aw)) * np.fft.fft2(Qs)).real

    R = 9
    idx = np.arange(-R, R + 1) % n
    Sc = C[np.ix_(idx, idx)]
    j, i = np.unravel_index(np.argmax(Sc), Sc.shape)
    dy = float(j - R)
    dx = float(i - R)
    if 0 < i < 2 * R:
        dx += _p3(Sc[j, i - 1], Sc[j, i], Sc[j, i + 1])
    if 0 < j < 2 * R:
        dy += _p3(Sc[j - 1, i], Sc[j, i], Sc[j + 1, i])

    # Stage 1: affine coarse registration, with a zero-displacement alternate.
    a1 = nd.gaussian_filter(P, sg1)
    b1 = nd.gaussian_filter(Q, sg1)
    ay1, ax1 = np.gradient(a1)
    w1f = weight(np.clip(s_loc + 5.0, 14.0, 20.0))
    ps = [np.array([dx, 0.0, 0.0, dy, 0.0, 0.0], dtype=float)]
    if abs(dx) > 0.75 or abs(dy) > 0.75:
        ps.append(np.zeros(6, dtype=float))
    ps = [run_lk(a1, b1, ax1, ay1, w1f, p, 3, 5, 1, 0.4) for p in ps]

    s_eval = float(np.clip(s_loc, 7.5, 12.0))
    wef = weight(s_eval)
    if len(ps) == 2:
        sc0 = ncc_score(ps[0], 3, a1, b1, wef)
        sc1 = ncc_score(ps[1], 3, a1, b1, wef)
        if abs(sc0 - sc1) >= 0.06:
            ps = [ps[0] if sc0 >= sc1 else ps[1]]

    # Convert affine parameters to quadratic-parameter layout.
    pqs = []
    for p in ps:
        pqs.append(np.array([p[0], p[1], p[2], 0.0, 0.0, 0.0,
                             p[3], p[4], p[5], 0.0, 0.0, 0.0], dtype=float))

    # Stage 2: quadratic registration at a wider effective support.
    a2 = nd.gaussian_filter(P, sg2)
    b2 = nd.gaussian_filter(Q, sg2)
    ay2, ax2 = np.gradient(a2)
    w2f = weight(np.clip(s_loc + 2.0, 11.0, 18.0))
    pqs = [run_lk(a2, b2, ax2, ay2, w2f, p, 6, 5, 3, 0.50) for p in pqs]

    # Stage 3: final local quadratic registration.
    a3 = nd.gaussian_filter(P, sg3)
    b3 = nd.gaussian_filter(Q, sg3)
    ay3, ax3 = np.gradient(a3)
    w3f = weight(s_loc)
    pqs = [run_lk(a3, b3, ax3, ay3, w3f, p, 6, 5, 3, 0.35) for p in pqs]

    def mean_disp(p):
        k = 8.25 / (S * S)
        u = p[0] + (p[3] + p[5]) * k
        v = p[6] + (p[9] + p[11]) * k
        return float(u), float(v)

    if len(pqs) == 1:
        u, v = mean_disp(pqs[0])
    else:
        sf0 = ncc_score(pqs[0], 6, a3, b3, wef)
        sf1 = ncc_score(pqs[1], 6, a3, b3, wef)
        u0, v0 = mean_disp(pqs[0])
        u1, v1 = mean_disp(pqs[1])
        if abs(sf0 - sf1) < 0.006 and (abs(u0 - u1) + abs(v0 - v1)) > 2.0:
            wt = 0.5 + 0.5 * np.tanh((sf0 - sf1) / 0.02)
            u = wt * u0 + (1.0 - wt) * u1
            v = wt * v0 + (1.0 - wt) * v1
        elif sf0 >= sf1:
            u, v = u0, v0
        else:
            u, v = u1, v1

    return float(u), float(v)
