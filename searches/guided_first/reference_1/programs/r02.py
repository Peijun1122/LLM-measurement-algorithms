import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _corr_init(af, bf, cy, cx, h=16, R=11):
    w = 2 * h
    ws = w + 2 * R

    T = af[cy - h:cy + h, cx - h:cx + h]
    S = bf[cy - h - R:cy + h + R, cx - h - R:cx + h + R]

    yy, xx = np.mgrid[:w, :w].astype(float)
    xx -= (w - 1) / 2.0
    yy -= (w - 1) / 2.0
    win = np.exp(-(xx * xx + yy * yy) / (2.0 * 10.0 * 10.0))
    tm = (T * win).sum() / (win.sum() + 1e-12)
    Tw = (T - tm) * win

    S0 = S - float(np.mean(S))

    N = 128
    Tp = np.zeros((N, N), dtype=float)
    Sp = np.zeros((N, N), dtype=float)
    Tp[:w, :w] = Tw
    Sp[:ws, :ws] = S0

    C = np.fft.ifft2(np.conj(np.fft.fft2(Tp)) *
                     np.fft.fft2(Sp)).real

    search = C[:2 * R + 1, :2 * R + 1]
    kj, ki = np.unravel_index(np.argmax(search), search.shape)
    kj, ki = int(kj), int(ki)

    dx, dy = ki - R, kj - R

    if 0 < ki < 2 * R:
        fx = _p3(C[kj, ki - 1], C[kj, ki], C[kj, ki + 1])
    else:
        fx = 0.0
    if 0 < kj < 2 * R:
        fy = _p3(C[kj - 1, ki], C[kj, ki], C[kj + 1, ki])
    else:
        fy = 0.0

    u0 = float(dx + fx)
    v0 = float(dy + fy)

    num = float(C[kj, ki])
    Sov = S0[kj:kj + w, ki:ki + w]
    den = np.sqrt(float((Tw * Tw).sum()) *
                  float((Sov * Sov).sum())) + 1e-12
    q = float(num / den)

    bad_edge = (ki <= 0 or ki >= 2 * R or kj <= 0 or kj >= 2 * R)
    return u0, v0, q, bad_edge


def _refine_patch(af, bf, cy, cx, u0, v0, h=16):
    w = 2 * h
    sl = (slice(cy - h, cy + h), slice(cx - h, cx + h))
    ap = af[sl]

    Yg, Xg = np.mgrid[cy - h:cy + h, cx - h:cx + h].astype(float)
    xloc = Xg - (cx - 0.5)
    yloc = Yg - (cy - 0.5)

    xn = xloc / 10.0
    yn = yloc / 10.0
    r2 = xloc * xloc + yloc * yloc
    win = np.exp(-r2 / (2.0 * 9.0 * 9.0))

    p = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], dtype=float)
    qoff = 0.0

    for _ in range(4):
        U = p[0] + p[1] * xn + p[2] * yn
        V = p[3] + p[4] * xn + p[5] * yn
        yy = Yg + V
        xx = Xg + U

        bw = nd.map_coordinates(bf, [yy, xx], order=3, mode='nearest')
        by, bx = np.gradient(bw)

        r = bw + qoff - ap
        s = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-6
        wgt = win / (1.0 + (r / (2.0 * s)) ** 2)

        J = np.empty((w * w, 7), dtype=float)
        gx = bx.ravel()
        gy = by.ravel()
        xn1 = xn.ravel()
        yn1 = yn.ravel()
        J[:, 0] = gx
        J[:, 1] = gx * xn1
        J[:, 2] = gx * yn1
        J[:, 3] = gy
        J[:, 4] = gy * xn1
        J[:, 5] = gy * yn1
        J[:, 6] = 1.0

        wv = wgt.ravel()
        rv = r.ravel()

        H = J.T @ (J * wv[:, None])
        g = J.T @ (wv * rv)

        tr = float(np.trace(H[:6, :6])) / 6.0 + 1e-12
        diag = np.array([1e-3, 8e-3, 8e-3, 1e-3, 8e-3, 8e-3, 0.0]) * tr
        H += np.diag(diag)
        H += np.eye(7) * (1e-10 * tr + 1e-15)

        try:
            dp = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break

        dp[0] = np.clip(dp[0], -0.7, 0.7)
        dp[3] = np.clip(dp[3], -0.7, 0.7)
        dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.5, 0.5)
        dp[6] = np.clip(dp[6], -5.0 * s, 5.0 * s)

        p += dp[:6]
        qoff += float(dp[6])

        p[0] = np.clip(p[0], -12.0, 12.0)
        p[3] = np.clip(p[3], -12.0, 12.0)
        p[[1, 2, 4, 5]] = np.clip(p[[1, 2, 4, 5]], -3.0, 3.0)

        if (abs(dp[0]) + abs(dp[3]) < 2e-3 and
                np.max(np.abs(dp[[1, 2, 4, 5]])) < 1e-2):
            break

    return float(p[0]), float(p[3])


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    # Remove the fixed camera-side scene, then mildly denoise the tracers.
    a = A - G
    b = B - G
    a -= np.median(a)
    b -= np.median(b)
    af = nd.gaussian_filter(a, 0.7, mode='nearest')
    bf = nd.gaussian_filter(b, 0.7, mode='nearest')

    centers = (48, 56, 64, 72, 80)
    xs, ys, us, vs, qs, bads = [], [], [], [], [], []

    for cy in centers:
        for cx in centers:
            u0, v0, q, bad = _corr_init(af, bf, cy, cx)
            u, v = _refine_patch(af, bf, cy, cx, u0, v0)

            xs.append(cx - 64.0)       # centre 63.5, patch centre cx-0.5
            ys.append(cy - 64.0)
            us.append(u)
            vs.append(v)
            qs.append(q)
            bads.append(bad)

    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    us = np.asarray(us, dtype=float)
    vs = np.asarray(vs, dtype=float)
    qs = np.clip(np.asarray(qs, dtype=float), 0.0, 1.0)
    bads = np.asarray(bads, dtype=bool)

    # Symmetric Gaussian weighting around the wanted centre.
    spatial = np.exp(-(xs * xs + ys * ys) / (2.0 * 13.0 * 13.0))
    rel = qs ** 1.5 + 0.002
    rel[bads] *= 0.2
    rel[(np.abs(us) > 10.5) | (np.abs(vs) > 10.5)] *= 0.2
    base_w = spatial * rel

    xn = xs / 16.0
    yn = ys / 16.0
    Bmat = np.stack([np.ones_like(xn), xn, yn,
                     xn * xn, xn * yn, yn * yn], axis=1)

    wcur = base_w.copy()
    au = np.zeros(6)
    av = np.zeros(6)

    for it in range(4):
        Hfit = Bmat.T @ (Bmat * wcur[:, None])
        tr = float(np.trace(Hfit)) / 6.0 + 1e-12
        ridge = np.diag(np.array([1e-8, 1e-4, 1e-4,
                                  1e-2, 1e-2, 1e-2]) * tr)
        Hfit = Hfit + ridge + np.eye(6) * 1e-12

        try:
            au = np.linalg.solve(Hfit, Bmat.T @ (wcur * us))
            av = np.linalg.solve(Hfit, Bmat.T @ (wcur * vs))
        except np.linalg.LinAlgError:
            break

        if it < 3:
            ru = us - Bmat @ au
            rv = vs - Bmat @ av
            rr = np.sqrt(ru * ru + rv * rv)
            sc = 1.4826 * float(np.median(np.abs(rr - np.median(rr)))) + 0.03
            rob = 1.0 / (1.0 + (rr / (2.5 * sc)) ** 2)
            wcur = base_w * rob

    # Mean of x^2 and y^2 over the central 10x10 is 8.25 pixels^2.
    k2 = 8.25 / (16.0 * 16.0)
    u_c = float(au[0] + k2 * (au[3] + au[5]))
    v_c = float(av[0] + k2 * (av[3] + av[5]))
    return u_c, v_c
