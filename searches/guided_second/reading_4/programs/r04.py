import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    h = np.asarray(I, float) - np.asarray(G, float)
    lo = nd.gaussian_filter(h, 0.7)
    bg = nd.gaussian_filter(h, 3.5)
    return np.maximum(lo - bg, 0.0)


def _par(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.6, 0.6))


def _initial(a, b):
    n = a.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(float)
    c = 0.5 * (n - 1)
    w = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * 24.0 ** 2))
    aa = (a - np.median(a)) * w
    bb = (b - np.median(b)) * w
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    R = 10
    q = n // 2
    S = C[q - R:q + R + 1, q - R:q + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    du = _par(S[j, i - 1], S[j, i], S[j, i + 1]) if 0 < i < 2 * R else 0.0
    dv = _par(S[j - 1, i], S[j, i], S[j + 1, i]) if 0 < j < 2 * R else 0.0
    return float(i - R + du), float(j - R + dv)


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    k = 16
    n = 96
    PA = PA[k:k + n, k:k + n]
    PB = PB[k:k + n, k:k + n]

    u0, v0 = _initial(PA, PB)
    yy, xx = np.mgrid[:n, :n].astype(float)

    U = np.full((n, n), u0, float)
    V = np.full((n, n), v0, float)

    # (image blur, local LK window, flow-update smoothing, iterations,
    #  interpolation order, max local step)
    stages = (
        (1.8, 10.0, 4.5, 4, 1, 1.8),
        (0.8, 7.0, 3.0, 3, 1, 1.1),
        (0.0, 5.0, 1.7, 3, 3, 0.75),
    )

    for sg, s_win, s_flow, iters, order, maxstep in stages:
        if sg > 0.0:
            aa = nd.gaussian_filter(PA, sg, mode='nearest')
            bb = nd.gaussian_filter(PB, sg, mode='nearest')
        else:
            aa, bb = PA, PB

        for _ in range(iters):
            yA = yy - 0.5 * V
            xA = xx - 0.5 * U
            yB = yy + 0.5 * V
            xB = xx + 0.5 * U

            Aw = nd.map_coordinates(aa, [yA, xA], order=order, mode='nearest')
            Bw = nd.map_coordinates(bb, [yB, xB], order=order, mode='nearest')

            gyA, gxA = np.gradient(Aw)
            gyB, gxB = np.gradient(Bw)
            gx = 0.5 * (gxA + gxB)
            gy = 0.5 * (gyA + gyB)
            r = Bw - Aw

            ins = (
                (yA >= 1.0) & (yA <= n - 2.0) &
                (xA >= 1.0) & (xA <= n - 2.0) &
                (yB >= 1.0) & (yB <= n - 2.0) &
                (xB >= 1.0) & (xB <= n - 2.0)
            )
            if not np.any(ins):
                continue

            sc = np.sqrt(np.mean(r[ins] * r[ins])) + 1e-9
            w = ins.astype(float) / (1.0 + (r / (2.0 * sc)) ** 2)

            gxw = gx * w
            gyw = gy * w
            rw = r * w

            Hxx = nd.gaussian_filter(gxw * gx, s_win, mode='nearest', truncate=3.0)
            Hxy = nd.gaussian_filter(gxw * gy, s_win, mode='nearest', truncate=3.0)
            Hyy = nd.gaussian_filter(gyw * gy, s_win, mode='nearest', truncate=3.0)
            bx = nd.gaussian_filter(gxw * r, s_win, mode='nearest', truncate=3.0)
            by = nd.gaussian_filter(gyw * r, s_win, mode='nearest', truncate=3.0)

            reg = 1e-3 * (Hxx + Hyy) + 1e-10
            a11 = Hxx + reg
            a22 = Hyy + reg
            det = a11 * a22 - Hxy * Hxy
            det = np.maximum(det, 1e-24)

            hu = -(a22 * bx - Hxy * by) / det
            hv = -(a11 * by - Hxy * bx) / det

            mag = np.hypot(hu, hv)
            fac = np.ones_like(mag)
            big = mag > maxstep
            fac[big] = maxstep / (mag[big] + 1e-12)
            hu *= fac
            hv *= fac

            hu = nd.gaussian_filter(hu, s_flow, mode='nearest', truncate=3.0)
            hv = nd.gaussian_filter(hv, s_flow, mode='nearest', truncate=3.0)

            U += hu
            V += hv
            U = np.clip(U, -11.0, 11.0)
            V = np.clip(V, -11.0, 11.0)

    c = n // 2
    sl = slice(c - 5, c + 5)
    u = float(np.mean(U[sl, sl]))
    v = float(np.mean(V[sl, sl]))

    if not (np.isfinite(u) and np.isfinite(v)):
        return float(u0), float(v0)
    return u, v
