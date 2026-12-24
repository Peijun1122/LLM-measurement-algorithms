import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    D -= np.median(D)
    # Remove residual low-frequency illumination and camera-background mismatch.
    D -= nd.gaussian_filter(D, 5.0)
    D -= np.median(D)
    s = 1.4826 * np.median(np.abs(D)) + 1e-6
    D /= s
    return np.clip(D, -8.0, 8.0)


def _sub(l, m, r):
    d = l - 2.0 * m + r
    if d < -1e-10:
        return float(np.clip(0.5 * (l - r) / d, -0.55, 0.55))
    if l > 1e-9 and r > 1e-9:
        dl = np.log(l) - 2.0 * np.log(m) + np.log(r)
        if dl < -1e-10:
            return float(np.clip(0.5 * (np.log(l) - np.log(r)) / dl,
                                 -0.55, 0.55))
    return 0.0


def _peak(C, R):
    cn = C.shape[0] // 2
    S = C[cn - R - 1:cn + R + 2, cn - R - 1:cn + R + 2]
    T = S[1:-1, 1:-1]
    jj, ii = np.unravel_index(np.argmax(T), T.shape)
    j, i = jj + 1, ii + 1
    c0 = float(S[j, i])
    if c0 <= 0.0:
        return None
    dx = _sub(float(S[j, i - 1]), c0, float(S[j, i + 1]))
    dy = _sub(float(S[j - 1, i]), c0, float(S[j + 1, i]))
    return (i - (R + 1) + dx, j - (R + 1) + dy)


def _corr_peak(a, b, w):
    # Weight only the first (reference) frame, preserving the A-coordinate
    # meaning of a forward registration.
    aw = a * w
    fa = np.fft.fft2(aw)
    fb = np.fft.fft2(b)
    C = np.fft.fftshift(np.fft.ifft2(np.conj(fa) * fb).real)
    return _peak(C, 11)


def _global_init(A, B):
    n = A.shape[0]
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * 18.0 * 18.0))
    pf = _corr_peak(A, B, w)
    pr = _corr_peak(B, A, w)
    if pf is None or pr is None:
        return 0.0, 0.0
    u = 0.5 * (pf[0] - pr[0])
    v = 0.5 * (pf[1] - pr[1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -10.5, 10.5)), float(np.clip(v, -10.5, 10.5))


def _count_particles(P):
    mx = nd.maximum_filter(P, size=3)
    return int(np.sum((P == mx) & (P > 3.8)))


def _solve(A, B, p0, sig_w):
    n = A.shape[0]
    c = (n - 1) / 2.0
    m = 80
    k = (n - m) // 2
    Y, X = np.mgrid[k:k + m, k:k + m].astype(float)
    xn = (X - c) / 10.0
    yn = (Y - c) / 10.0
    r2 = (X - c) ** 2 + (Y - c) ** 2
    wloc = np.exp(-r2 / (2.0 * sig_w * sig_w))

    p = np.asarray(p0, float).copy()
    levels = ((2.2, 5), (1.0, 5), (0.0, 7))

    for blur, iters in levels:
        if blur > 0.0:
            aa = nd.gaussian_filter(A, blur)
            bb = nd.gaussian_filter(B, blur)
        else:
            aa = A
            bb = B

        ay, ax = np.gradient(aa)
        by, bx = np.gradient(bb)
        ac = nd.spline_filter(aa, order=3, mode='mirror')
        bc = nd.spline_filter(bb, order=3, mode='mirror')

        for _ in range(iters):
            U = p[0] + p[1] * xn + p[2] * yn
            V = p[3] + p[4] * xn + p[5] * yn

            xa = X - 0.5 * U
            ya = Y - 0.5 * V
            xb = X + 0.5 * U
            yb = Y + 0.5 * V

            valid = ((xa > 2.0) & (xa < n - 3.0) &
                     (xb > 2.0) & (xb < n - 3.0) &
                     (ya > 2.0) & (ya < n - 3.0) &
                     (yb > 2.0) & (yb < n - 3.0)).astype(float)

            Aw = nd.map_coordinates(ac, [ya, xa], order=3,
                                    prefilter=False, mode='mirror')
            Bw = nd.map_coordinates(bc, [yb, xb], order=3,
                                    prefilter=False, mode='mirror')

            gxa = nd.map_coordinates(ax, [ya, xa], order=1, mode='nearest')
            gya = nd.map_coordinates(ay, [ya, xa], order=1, mode='nearest')
            gxb = nd.map_coordinates(bx, [yb, xb], order=1, mode='nearest')
            gyb = nd.map_coordinates(by, [yb, xb], order=1, mode='nearest')

            gx = 0.5 * (gxa + gxb)
            gy = 0.5 * (gya + gyb)
            r = Bw - Aw

            wv = wloc * valid
            sw = float(np.sum(wv)) + 1e-12
            sc = np.sqrt(float(np.sum(wv * r * r)) / sw)
            cc = max(2.5 * sc, 1.0)
            w = wv / (1.0 + (r / cc) ** 2)

            J = np.stack([
                gx, gx * xn, gx * yn,
                gy, gy * xn, gy * yn
            ], axis=-1).reshape(-1, 6)
            wf = w.reshape(-1)
            rf = r.reshape(-1)

            H = J.T @ (J * wf[:, None])
            rhs = -(J.T @ (wf * rf))
            tr = float(np.trace(H)) / 6.0 + 1e-12
            reg = tr * np.array([1e-4, 1e-2, 1e-2,
                                 1e-4, 1e-2, 1e-2])
            reg += np.array([1e-8, 1e-7, 1e-7, 1e-8, 1e-7, 1e-7])
            try:
                dp = np.linalg.solve(H + np.diag(reg), rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dp)):
                break

            dp[0] = np.clip(dp[0], -0.8, 0.8)
            dp[3] = np.clip(dp[3], -0.8, 0.8)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.55, 0.55)
            p += dp

            p[0] = np.clip(p[0], -11.0, 11.0)
            p[3] = np.clip(p[3], -11.0, 11.0)
            p[[1, 2, 4, 5]] = np.clip(p[[1, 2, 4, 5]], -5.0, 5.0)

            if np.max(np.abs(dp)) < 1e-3:
                break

    return p


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    cnt = 0.5 * (_count_particles(PA) + _count_particles(PB))
    dens = 100.0 * cnt / float(PA.size)
    sig_w = float(np.clip(8.0 * np.sqrt(3.0 / max(dens, 0.6)),
                          5.8, 11.5))

    u0, v0 = _global_init(PA, PB)
    p0 = np.array([u0, 0.0, 0.0, v0, 0.0, 0.0], float)
    p = _solve(PA, PB, p0, sig_w)

    u = float(p[0])
    v = float(p[3])
    if not (np.isfinite(u) and np.isfinite(v)):
        return u0, v0
    return u, v
