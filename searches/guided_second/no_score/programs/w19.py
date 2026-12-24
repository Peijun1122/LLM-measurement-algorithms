import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _prep(I, G):
    D = np.asarray(I, dtype=np.float64) - np.asarray(G, dtype=np.float64)
    return (nd.gaussian_filter(D, 0.75, mode='nearest') -
            nd.gaussian_filter(D, 3.5, mode='nearest'))


def _patch_corr(A, B, cy, cx, w, R, win, sumw):
    r0 = int(round(cy - (w - 1) * 0.5))
    c0 = int(round(cx - (w - 1) * 0.5))
    if r0 < 0 or c0 < 0 or r0 + w > A.shape[0] or c0 + w > A.shape[1]:
        return 0.0, 0.0, 0.0

    ap = A[r0:r0 + w, c0:c0 + w]
    bp = B[r0:r0 + w, c0:c0 + w]

    P = (ap - np.sum(ap * win) / sumw) * win
    Q = (bp - np.sum(bp * win) / sumw) * win

    nrm = np.sqrt(np.sum(P * P) * np.sum(Q * Q)) + 1e-12
    C = np.fft.irfft2(np.conj(np.fft.rfft2(P)) * np.fft.rfft2(Q), s=(w, w))
    Cs = np.fft.fftshift(C)

    c = w // 2
    sub = Cs[c - R:c + R + 1, c - R:c + R + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    if iy == 0 or ix == 0 or iy == 2 * R or ix == 2 * R:
        return 0.0, 0.0, 0.0

    py = c - R + iy
    px = c - R + ix
    peak = Cs[py, px]
    if peak <= 0.0:
        return 0.0, 0.0, 0.0

    sy = _p3(Cs[py - 1, px], peak, Cs[py + 1, px])
    sx = _p3(Cs[py, px - 1], peak, Cs[py, px + 1])
    dx = (px - c) + sx
    dy = (py - c) + sy
    q = float(np.clip(peak / nrm, 0.0, 1.0))
    return dx, dy, q


def _global_vec(A, B):
    n = A.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(np.float64)
    xx -= (n - 1) * 0.5
    yy -= (n - 1) * 0.5
    win = np.exp(-(xx * xx + yy * yy) / (2.0 * 30.0 ** 2))
    dx, dy, _ = _patch_corr(A, B, (n - 1) * 0.5, (n - 1) * 0.5,
                            n, 10, win, win.sum())
    return dx, dy


def _initial_poly(A, B):
    L = 20.0
    w = 48
    R = 10
    yy, xx = np.mgrid[:w, :w].astype(np.float64)
    xx -= (w - 1) * 0.5
    yy -= (w - 1) * 0.5
    sigw = w / 4.5
    win = np.exp(-(xx * xx + yy * yy) / (2.0 * sigw * sigw))
    sumw = win.sum()

    offsets = np.array([-24.0, -12.0, 0.0, 12.0, 24.0])
    gx = []
    gy = []
    qs = []
    us = []
    vs = []
    for oy in offsets:
        for ox in offsets:
            dx, dy, q = _patch_corr(A, B, 63.5 + oy, 63.5 + ox,
                                    w, R, win, sumw)
            gx.append(ox)
            gy.append(oy)
            qs.append(q)
            us.append(dx)
            vs.append(dy)

    gx = np.asarray(gx)
    gy = np.asarray(gy)
    qs = np.asarray(qs)
    us = np.asarray(us)
    vs = np.asarray(vs)

    xn = gx / L
    yn = gy / L
    K = np.stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn],
                 axis=1)
    wspace = np.exp(-(gx * gx + gy * gy) / (2.0 * 24.0 ** 2))
    base = (qs ** 2) * wspace
    base = np.where(qs > 0.0, base, 0.0)

    def fit_one(y, wgt):
        if np.sum(wgt) < 1e-9:
            return None
        wt = wgt.copy()
        coef = np.zeros(6)
        for _ in range(3):
            H = K.T @ (K * wt[:, None])
            tr = np.trace(H)
            Hr = H + np.eye(6) * (1e-6 * tr + 1e-10)
            rhs = K.T @ (wt * y)
            try:
                coef = np.linalg.solve(Hr, rhs)
            except Exception:
                return None
            res = y - K @ coef
            den = np.sum(wt) + 1e-12
            sc = np.sqrt(np.sum(wt * res * res) / den) + 0.05
            wt = wgt / (1.0 + (res / (2.0 * sc)) ** 2)
        return coef

    cu = fit_one(us, base)
    cv = fit_one(vs, base)
    gu, gv = _global_vec(A, B)

    if cu is None or cv is None or not np.all(np.isfinite(cu)) or not np.all(np.isfinite(cv)):
        return np.array([gu, 0, 0, 0, 0, 0, gv, 0, 0, 0, 0, 0], dtype=float)

    pu = K @ cu
    pv = K @ cv
    if (np.max(np.abs(pu)) > 15.0 or np.max(np.abs(pv)) > 15.0 or
            abs(cu[0]) > 12.0 or abs(cv[0]) > 12.0):
        return np.array([gu, 0, 0, 0, 0, 0, gv, 0, 0, 0, 0, 0], dtype=float)

    return np.concatenate([cu, cv]).astype(float)


def _refine(A, B, p):
    st = 16
    n = 96
    L = 20.0

    Yl, Xl = np.mgrid[0:n, 0:n].astype(np.float64)
    xg = (Xl + st - 63.5)
    yg = (Yl + st - 63.5)
    xf = (xg / L).ravel()
    yf = (yg / L).ravel()

    K = np.stack([np.ones_like(xf), xf, yf, xf * xf, xf * yf, yf * yf],
                 axis=1)
    w0 = np.exp(-(xg * xg + yg * yg).ravel() / (2.0 * 24.0 ** 2))
    yloc = Yl.ravel()
    xloc = Xl.ravel()

    acrop = A[st:st + n, st:st + n]
    bcrop = B[st:st + n, st:st + n]
    p = np.asarray(p, dtype=np.float64).copy()

    stages = ((2.0, 5, 1.0), (1.2, 4, 0.5), (0.6, 4, 0.25), (0.0, 3, 0.12))
    for sg, nit, frac in stages:
        if sg > 0.0:
            aa = nd.gaussian_filter(acrop, sg, mode='nearest')
            bb = nd.gaussian_filter(bcrop, sg, mode='nearest')
        else:
            aa = acrop
            bb = bcrop

        bsf = nd.spline_filter(bb, order=3, mode='nearest')
        af = aa.ravel()
        ax = np.gradient(aa, axis=1).ravel()
        ay = np.gradient(aa, axis=0).ravel()

        for _ in range(nit):
            U = K @ p[:6]
            V = K @ p[6:]
            yy = yloc + V
            xx = xloc + U

            bw = nd.map_coordinates(bsf, [yy, xx], order=3,
                                    mode='nearest', prefilter=False)
            bw2 = bw.reshape(n, n)
            bx = np.gradient(bw2, axis=1).ravel()
            by = np.gradient(bw2, axis=0).ravel()
            gx = 0.5 * (ax + bx)
            gy = 0.5 * (ay + by)

            rf = bw - af
            ins = ((yy >= 1.0) & (yy <= n - 2.0) &
                   (xx >= 1.0) & (xx <= n - 2.0)).astype(np.float64)
            ww = w0 * ins
            den = np.sum(ww) + 1e-12
            rms = np.sqrt(np.sum(ww * rf * rf) / den)
            med = np.median(rf)
            mad = 1.4826 * np.median(np.abs(rf - med))
            sc = max(mad, frac * rms, 1e-9)
            wt = ww / (1.0 + (rf / (2.0 * sc)) ** 2)

            Ju = K * gx[:, None]
            Jv = K * gy[:, None]
            J = np.concatenate((Ju, Jv), axis=1)
            Jw = J * wt[:, None]
            H = J.T @ Jw
            rhs = J.T @ (wt * rf)

            tr = np.trace(H)
            reg_fac = 1e-5 * tr + 1e-10
            reg = np.array([1, 1, 1, 20, 20, 20,
                            1, 1, 1, 20, 20, 20], dtype=float) * reg_fac
            try:
                dp = -np.linalg.solve(H + np.diag(reg), rhs)
            except Exception:
                break

            dp[0] = np.clip(dp[0], -0.8, 0.8)
            dp[6] = np.clip(dp[6], -0.8, 0.8)
            hi = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]
            dp[hi] = np.clip(dp[hi], -0.35, 0.35)
            p += dp

            if (abs(dp[0]) + abs(dp[6]) < 5e-4 and
                    np.max(np.abs(dp[[1, 2, 7, 8]])) < 5e-4):
                break
    return p


def estimate(A, B, G):
    A0 = _prep(A, G)
    B0 = _prep(B, G)

    p0 = _initial_poly(A0, B0)
    p = _refine(A0, B0, p0)

    # Mean over the central 10x10 pixels, centered between 63 and 64.
    # For columns/rows 59..68, mean((i-63.5)^2) = 8.25, normalized by L^2=400.
    q2 = 8.25 / 400.0
    u = p[0] + (p[3] + p[5]) * q2
    v = p[6] + (p[9] + p[11]) * q2

    if not (np.isfinite(u) and np.isfinite(v)) or np.hypot(u, v) > 12.0:
        u, v = _global_vec(A0, B0)

    return float(u), float(v)
