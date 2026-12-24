import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    X = I.astype(np.float64) - G.astype(np.float64)
    X = X - nd.gaussian_filter(X, 6.0, mode='nearest')
    X = nd.gaussian_filter(X, 0.5, mode='nearest')
    return X


def _xcorr_init(a, b):
    n = a.shape[0]
    c = 0.5 * (n - 1)
    y, x = np.mgrid[:n, :n].astype(np.float64)
    W = np.exp(-((x - c) ** 2 + (y - c) ** 2) / (2.0 * 15.0 ** 2))
    sw = W.sum() + 1e-12
    aa = (a - np.sum(a * W) / sw) * W
    bb = (b - np.sum(b * W) / sw) * W
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    R = 10
    c0 = n // 2
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)

    def vert(l, m, r):
        d = l - 2.0 * m + r
        if d >= -1e-12:
            return 0.0
        return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))

    dx = 0.0
    dy = 0.0
    if 0 < i < S.shape[1] - 1:
        dx = vert(S[j, i - 1], S[j, i], S[j, i + 1])
    if 0 < j < S.shape[0] - 1:
        dy = vert(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(np.clip(i - R + dx, -9.0, 9.0)), float(np.clip(j - R + dy, -9.0, 9.0))


def estimate(A, B, G):
    a0 = _prep(A, G)
    b0 = _prep(B, G)

    scale = np.sqrt(0.5 * (np.mean(a0 * a0) + np.mean(b0 * b0))) + 1e-12
    a0 = a0 / scale
    b0 = b0 / scale

    u_init, v_init = _xcorr_init(a0, b0)

    ap = [a0]
    bp = [b0]
    for _ in range(3):
        ap.append(nd.gaussian_filter(ap[-1], 1.0, mode='nearest')[::2, ::2])
        bp.append(nd.gaussian_filter(bp[-1], 1.0, mode='nearest')[::2, ::2])

    # Levels: 16, 32, 64, 128.
    u = np.full((16, 16), u_init / 8.0, dtype=np.float64)
    v = np.full((16, 16), v_init / 8.0, dtype=np.float64)
    u = np.clip(u, -1.3, 1.3)
    v = np.clip(v, -1.3, 1.3)

    sigmas = {3: 1.8, 2: 2.2, 1: 2.8, 0: 3.5}
    iters = {3: 6, 2: 5, 1: 4, 0: 5}
    steps = {3: 1.1, 2: 0.9, 1: 0.7, 0: 0.55}

    for lev in (3, 2, 1, 0):
        a = ap[lev]
        b = bp[lev]
        n = a.shape[0]

        if lev != 3:
            u = nd.zoom(u, 2.0, order=1, mode='nearest') * 2.0
            v = nd.zoom(v, 2.0, order=1, mode='nearest') * 2.0
            u = nd.gaussian_filter(u, 0.6, mode='nearest')
            v = nd.gaussian_filter(v, 0.6, mode='nearest')

        Y, X = np.mgrid[:n, :n].astype(np.float64)
        gya, gxa = np.gradient(a)
        sig = sigmas[lev]
        step = steps[lev]
        order = 3 if lev <= 1 else 1

        for _ in range(iters[lev]):
            yy = Y + v
            xx = X + u
            bw = nd.map_coordinates(
                b, [yy, xx], order=order, mode='constant', cval=0.0, prefilter=True
            )
            mask = (yy >= 0.0) & (yy <= n - 1.0) & (xx >= 0.0) & (xx <= n - 1.0)

            r = bw - a
            gyb, gxb = np.gradient(bw)
            gx = 0.5 * (gxa + gxb)
            gy = 0.5 * (gya + gyb)

            rr = r[mask]
            rms = np.sqrt(np.mean(rr * rr) + 1e-18) if rr.size else 1.0
            thr = 2.0 * rms + 1e-12
            ar = np.abs(r)
            w = np.ones_like(r)
            big = ar > thr
            w[big] = thr / ar[big]
            w *= mask

            wgx2 = w * gx * gx
            wgy2 = w * gy * gy
            wgxy = w * gx * gy
            wgxr = w * gx * r
            wgyr = w * gy * r

            Sxx = nd.gaussian_filter(wgx2, sig, mode='nearest')
            Syy = nd.gaussian_filter(wgy2, sig, mode='nearest')
            Sxy = nd.gaussian_filter(wgxy, sig, mode='nearest')
            Sxt = nd.gaussian_filter(wgxr, sig, mode='nearest')
            Syt = nd.gaussian_filter(wgyr, sig, mode='nearest')

            tr = Sxx + Syy
            lam = 0.01 * (np.mean(tr) + 1e-12) + 1e-12
            A11 = Sxx + lam
            A22 = Syy + lam
            det = A11 * A22 - Sxy * Sxy
            det = np.where(det > 1e-20, det, 1e-20)

            du = -(A22 * Sxt - Sxy * Syt) / det
            dv = -(A11 * Syt - Sxy * Sxt) / det

            du = np.clip(du, -step, step)
            dv = np.clip(dv, -step, step)

            sm = 0.7 if lev > 0 else 0.55
            du = nd.gaussian_filter(du, sm, mode='nearest')
            dv = nd.gaussian_filter(dv, sm, mode='nearest')

            u = np.clip(u + du, -9.0, 9.0)
            v = np.clip(v + dv, -9.0, 9.0)

    # Central 10 x 10 pixels, symmetric about the point between 63 and 64.
    sl = slice(59, 69)
    return float(np.mean(u[sl, sl])), float(np.mean(v[sl, sl]))
