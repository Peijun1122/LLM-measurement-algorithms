import numpy as np
from scipy import ndimage as nd
from scipy import optimize as opt


def _para(l, m, r):
    den = l - 2.0 * m + r
    if den < -1e-12:
        v = 0.5 * (l - r) / den
        return float(np.clip(v, -0.5, 0.5))
    return 0.0


def _fft_init(a, b, cx, cy):
    n = a.shape[0]
    yy, xx = np.mgrid[:n, :n]
    sigma = 10.0
    w = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma)))
    wa = w * (a - np.median(a))

    FA = np.fft.fft2(wa)
    FB = np.fft.fft2(b)
    C = np.fft.fftshift(np.fft.ifft2(np.conj(FA) * FB).real)

    FW = np.fft.fft2(w)
    FB2 = np.fft.fft2(b * b)
    E = np.fft.fftshift(np.fft.ifft2(np.conj(FW) * FB2).real)
    S = C / np.sqrt(np.maximum(E, 1e-12))

    c0 = n // 2
    R = 10
    sub = S[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    j = c0 - R + jj
    i = c0 - R + ii

    du = (i - c0) + _para(S[j, max(i - 1, 0)], S[j, i],
                          S[j, min(i + 1, n - 1)])
    dv = (j - c0) + _para(S[max(j - 1, 0), i], S[j, i],
                          S[min(j + 1, n - 1), i])
    return float(du), float(dv)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    a = A - G
    b = B - G
    a -= np.median(a)
    b -= np.median(b)

    # Remove residual static structures and slow illumination variations.
    a = a - nd.gaussian_filter(a, 6.0)
    b = b - nd.gaussian_filter(b, 6.0)
    a = nd.gaussian_filter(a, 0.65)
    b = nd.gaussian_filter(b, 0.65)

    cx = cy = (n - 1) / 2.0
    u, v = _fft_init(a, b, cx, cy)
    u = float(np.clip(u, -9.5, 9.5))
    v = float(np.clip(v, -9.5, 9.5))

    lo, hi = 40, 88                      # 48 x 48 around pixel 63.5
    Yg, Xg = np.mgrid[lo:hi, lo:hi].astype(float)
    Ap = a[lo:hi, lo:hi]
    bspl = nd.spline_filter(b, order=3, mode='nearest')

    def run_scale(sigma, x0):
        w = np.exp(-(((Xg - cx) ** 2 + (Yg - cy) ** 2) /
                     (2.0 * sigma * sigma)))
        ws = float(w.sum()) + 1e-12
        am = float((w * Ap).sum() / ws)
        a0 = Ap - am
        wa = w * a0
        sa2 = float((w * a0 * a0).sum()) + 1e-30

        def fun(q):
            uu, vv = float(q[0]), float(q[1])
            if abs(uu) > 11.0 or abs(vv) > 11.0:
                return 1e3 + abs(uu) + abs(vv)
            bs = nd.map_coordinates(
                bspl, [Yg + vv, Xg + uu], order=3,
                prefilter=False, mode='nearest'
            )
            num = float((wa * bs).sum())
            sb = float((w * bs).sum())
            sb2 = float((w * bs * bs).sum()) - sb * sb / ws
            if sb2 <= 1e-16:
                return 1.0
            corr = num / np.sqrt(sa2 * sb2 + 1e-30)
            return -float(corr)

        simplex = np.array([[x0[0], x0[1]],
                            [x0[0] + 0.8, x0[1]],
                            [x0[0], x0[1] + 0.8]])
        res = opt.minimize(
            fun, np.array(x0, float), method='Nelder-Mead',
            options={'initial_simplex': simplex, 'xatol': 1e-3,
                     'fatol': 1e-6, 'maxiter': 28}
        )
        q = res.x
        if not (np.isfinite(q[0]) and np.isfinite(q[1])):
            return float(x0[0]), float(x0[1])
        return float(q[0]), float(q[1])

    u, v = run_scale(11.0, (u, v))
    u, v = run_scale(8.0, (u, v))

    return float(u), float(v)
