import numpy as np
from scipy import ndimage as nd
from scipy import optimize as opt


def _phase_init(a, b):
    n = a.shape[0]
    m = 48
    lo = (n - m) // 2
    ca = nd.gaussian_filter(a, 0.6)[lo:lo + m, lo:lo + m].astype(float, copy=True)
    cb = nd.gaussian_filter(b, 0.6)[lo:lo + m, lo:lo + m].astype(float, copy=True)
    ca -= ca.mean()
    cb -= cb.mean()
    w = np.outer(np.hanning(m), np.hanning(m))
    FA = np.fft.fft2(ca * w)
    FB = np.fft.fft2(cb * w)
    F = np.conj(FA) * FB
    C = np.fft.fftshift(np.fft.ifft2(F / (np.abs(F) + 1e-9)).real)

    c0 = m // 2
    R = 11
    sub = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    j = c0 - R + jj
    i = c0 - R + ii
    j = int(np.clip(j, 1, m - 2))
    i = int(np.clip(i, 1, m - 2))

    P = np.maximum(C[j - 1:j + 2, i - 1:i + 2], 0.0)
    sw = float(P.sum())
    if sw > 1e-12:
        yy, xx = np.mgrid[j - 1:j + 2, i - 1:i + 2]
        du = float((P * xx).sum() / sw) - c0
        dv = float((P * yy).sum() / sw) - c0
    else:
        du = float(i - c0)
        dv = float(j - c0)

    if not (np.isfinite(du) and np.isfinite(dv)):
        du = dv = 0.0
    return float(np.clip(du, -10.5, 10.5)), float(np.clip(dv, -10.5, 10.5))


def _opt_scale(Ap, bsc, Xg, Yg, dx, dy, w, p0, lam, maxit):
    ws = float(w.sum()) + 1e-12
    mu_a = float((w * Ap).sum() / ws)
    a0 = Ap - mu_a
    wa = w * a0
    SA = float((w * a0 * a0).sum()) + 1e-20

    bspl = nd.spline_filter(bsc, order=3, mode='nearest')
    By, Bx = np.gradient(bsc)

    def fun(p):
        u, v, ux, uy, vx, vy = p
        xs = Xg + u + ux * dx + uy * dy
        ys = Yg + v + vx * dx + vy * dy

        bw = nd.map_coordinates(bspl, [ys, xs], order=3,
                                prefilter=False, mode='nearest')
        mu_b = float((w * bw).sum() / ws)
        b0 = bw - mu_b

        N = float((wa * b0).sum())
        SB = float((w * b0 * b0).sum()) + 1e-20
        denom = np.sqrt(SA * SB) + 1e-20
        corr = N / denom

        bx = nd.map_coordinates(Bx, [ys, xs], order=1, mode='nearest')
        by = nd.map_coordinates(By, [ys, xs], order=1, mode='nearest')
        bp = (bx, by, bx * dx, bx * dy, by * dx, by * dy)

        grad = np.empty(6, float)
        for k, q in enumerate(bp):
            Np = float((wa * q).sum())
            SBp = float((w * b0 * q).sum())
            dcorr = Np / denom - corr * SBp / SB
            grad[k] = -dcorr

        obj = -corr + lam * (ux * ux + uy * uy + vx * vx + vy * vy)
        grad[2] += 2.0 * lam * ux
        grad[3] += 2.0 * lam * uy
        grad[4] += 2.0 * lam * vx
        grad[5] += 2.0 * lam * vy
        if not np.isfinite(obj) or not np.all(np.isfinite(grad)):
            return 1.0, np.zeros(6, float)
        return float(obj), grad

    p_init = np.asarray(p0, float).copy()
    p_init[0:2] = np.clip(p_init[0:2], -11.0, 11.0)
    p_init[2:6] = np.clip(p_init[2:6], -0.8, 0.8)

    bounds = [(-11.0, 11.0), (-11.0, 11.0),
              (-0.8, 0.8), (-0.8, 0.8),
              (-0.8, 0.8), (-0.8, 0.8)]
    res = opt.minimize(
        fun, p_init, jac=True, method='L-BFGS-B', bounds=bounds,
        options={'maxiter': maxit, 'maxfun': 70,
                 'ftol': 1e-9, 'gtol': 1e-5, 'maxls': 12}
    )
    q = np.asarray(res.x, float)
    if not np.all(np.isfinite(q)):
        return p_init
    return q


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    # Remove camera-side structure, residual illumination, and very slow gradients.
    a = A - G
    b = B - G
    a -= np.median(a)
    b -= np.median(b)
    a = a - nd.gaussian_filter(a, 6.0)
    b = b - nd.gaussian_filter(b, 6.0)

    u0, v0 = _phase_init(a, b)

    cx = (n - 1) / 2.0
    cy = (n - 1) / 2.0
    lo, hi = 40, 88
    Xg, Yg = np.mgrid[lo:hi, lo:hi].astype(float)
    dx = Xg - cx
    dy = Yg - cy

    p = np.array([u0, v0, 0.0, 0.0, 0.0, 0.0], float)

    # Coarse-to-fine affine ZNCC registration around the measurement centre.
    stages = (
        (1.80, 12.5, 0.006, 13),
        (1.00, 11.5, 0.010, 14),
        (0.55, 10.5, 0.014, 15),
    )

    for sig, sig_w, lam, maxit in stages:
        asc = nd.gaussian_filter(a, sig)
        bsc = nd.gaussian_filter(b, sig)
        Ap = asc[lo:hi, lo:hi]
        w = np.exp(-((Xg - cx) ** 2 + (Yg - cy) ** 2) /
                   (2.0 * sig_w * sig_w))
        p = _opt_scale(Ap, bsc, Xg, Yg, dx, dy, w, p, lam, maxit)

    u = float(p[0])
    v = float(p[1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return float(u0), float(v0)
    return float(np.clip(u, -11.5, 11.5)), float(np.clip(v, -11.5, 11.5))
