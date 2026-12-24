import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _initial_translation(a, b):
    n = a.shape[0]
    sa = nd.gaussian_filter(a, 1.0, mode='nearest')
    sb = nd.gaussian_filter(b, 1.0, mode='nearest')
    yy, xx = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    win = np.exp(-(((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 16.0 ** 2)))
    aw = sa * win
    aw -= aw.mean()
    sb = sb - sb.mean()
    F = np.fft.ifft2(np.conj(np.fft.fft2(aw)) * np.fft.fft2(sb)).real
    R = 10
    idx = np.arange(-R, R + 1) % n
    S = F[np.ix_(idx, idx)]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    dv = float(idx[jj])
    du = float(idx[ii])
    if 0 < ii < 2 * R:
        du += _p3(S[jj, ii - 1], S[jj, ii], S[jj, ii + 1])
    if 0 < jj < 2 * R:
        dv += _p3(S[jj - 1, ii], S[jj, ii], S[jj + 1, ii])
    return float(np.clip(du, -8.0, 8.0)), float(np.clip(dv, -8.0, 8.0))


def estimate(A, B, G=None):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if G is not None:
        g = np.asarray(G, dtype=float)
        a = A - g
        b = B - g
    else:
        a = A - np.median(A)
        b = B - np.median(B)
    a = a - np.median(a)
    b = b - np.median(b)

    u0, v0 = _initial_translation(a, b)

    # Central region and coordinates centred midway between pixels 63 and 64.
    s, e = 28, 100               # 72 x 72
    Y, X = np.mgrid[s:e, s:e].astype(float)
    x = X - 63.5
    y = Y - 63.5
    xr = x.ravel()
    yr = y.ravel()
    L = 14.0
    xn = xr / L
    yn = yr / L
    N = xr.size
    ones = np.ones(N)

    pu = np.zeros(6, dtype=float)
    pv = np.zeros(6, dtype=float)
    pu[0] = u0
    pv[0] = v0

    # (smoothing sigma, number of model basis functions, iterations,
    #  spatial Gaussian sigma, relative ridge)
    schedule = (
        (2.0, 3, 4, 16.0, 2.0e-3),
        (1.2, 6, 4, 15.0, 3.0e-4),
        (0.7, 6, 5, 14.0, 2.0e-5),
    )

    for sig, nb, iters, sw, damp in schedule:
        sa = nd.gaussian_filter(a, sig, mode='nearest')
        sb = nd.gaussian_filter(b, sig, mode='nearest')
        sb_spl = nd.spline_filter(sb, order=3, mode='nearest')
        ar = sa[s:e, s:e]
        ay, ax = np.gradient(ar)

        if nb == 3:
            phi = np.stack((ones, xn, yn), axis=1)
        else:
            phi = np.stack((ones, xn, yn, xn * xn, xn * yn, yn * yn), axis=1)

        w0 = np.exp(-((xr * xr + yr * yr) / (2.0 * sw * sw)))
        shape = ar.shape

        for _ in range(iters):
            U = (phi @ pu[:nb]).reshape(shape)
            V = (phi @ pv[:nb]).reshape(shape)
            xxg = X + U
            yyg = Y + V
            valid = ((xxg >= 1.0) & (xxg <= 126.0) &
                     (yyg >= 1.0) & (yyg <= 126.0))
            bw = nd.map_coordinates(
                sb_spl, [yyg, xxg], order=3, mode='nearest', prefilter=False
            )
            r = bw - ar
            by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)

            base = w0 * valid.ravel()
            rv = r.ravel()
            denom = base.sum() + 1e-12
            sc = np.sqrt((base * rv * rv).sum() / denom) + 1e-12
            t = 3.5 * sc
            wrob = np.minimum(1.0, t / (np.abs(rv) + 1e-12))
            ww = base * wrob

            gxf = gx.ravel()
            gyf = gy.ravel()
            J = np.empty((N, 2 * nb), dtype=float)
            J[:, :nb] = gxf[:, None] * phi
            J[:, nb:] = gyf[:, None] * phi

            H = J.T @ (J * ww[:, None])
            rhs = J.T @ (ww * rv)
            md = np.mean(np.diag(H))
            H += np.eye(2 * nb) * (damp * md + 1e-12)

            dp = -np.linalg.solve(H, rhs)
            du = dp[:nb].copy()
            dv = dp[nb:].copy()
            du[0] = np.clip(du[0], -1.5, 1.5)
            dv[0] = np.clip(dv[0], -1.5, 1.5)
            if nb > 1:
                du[1:3] = np.clip(du[1:3], -0.75, 0.75)
                dv[1:3] = np.clip(dv[1:3], -0.75, 0.75)
            if nb > 3:
                du[3:nb] = np.clip(du[3:nb], -0.35, 0.35)
                dv[3:nb] = np.clip(dv[3:nb], -0.35, 0.35)
            pu[:nb] += du
            pv[:nb] += dv

    # Mean over the central 10x10 pixels: x,y are symmetric around 63.5,
    # so mean(x^2/L^2) = mean(y^2/L^2) = 8.25 / L^2.
    k = 8.25 / (L * L)
    u = pu[0] + k * (pu[3] + pu[5])
    v = pv[0] + k * (pv[3] + pv[5])
    return float(u), float(v)
