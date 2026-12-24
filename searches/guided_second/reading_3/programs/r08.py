import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    D -= np.median(D)
    D -= nd.gaussian_filter(D, 5.0, mode="reflect")
    D -= np.median(D)
    s = 1.4826 * np.median(np.abs(D)) + 1e-6
    D /= s
    return np.clip(D, -8.0, 8.0)


def _sub(l, m, r):
    d = l - 2.0 * m + r
    if d < -1e-10:
        return float(np.clip(0.5 * (l - r) / d, -0.55, 0.55))
    if l > 1e-9 and m > 1e-9 and r > 1e-9:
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


def _global_init(A, B):
    n = A.shape[0]
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)
    w = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * 20.0 * 20.0))
    a = A * w
    b = B * w
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real)
    pf = _peak(C, 12)
    pr = _peak(C[::-1, ::-1], 12)
    if pf is None or pr is None:
        return 0.0, 0.0
    u = 0.5 * (pf[0] - pr[0])
    v = 0.5 * (pf[1] - pr[1])
    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return (float(np.clip(u, -10.5, 10.5)),
            float(np.clip(v, -10.5, 10.5)))


def _count_particles(P):
    mx = nd.maximum_filter(P, size=3)
    return int(np.sum((P == mx) & (P > 3.8)))


def _demons(A, B, U, V, iters, sigma_s, blur, alpha, maxstep, order):
    n = A.shape[0]
    if blur > 0.0:
        A = nd.gaussian_filter(A, blur, mode="reflect")
        B = nd.gaussian_filter(B, blur, mode="reflect")

    gyA, gxA = np.gradient(A)
    gyB, gxB = np.gradient(B)

    if order == 3:
        Ac = nd.spline_filter(A, order=3, mode="mirror")
        Bc = nd.spline_filter(B, order=3, mode="mirror")
    else:
        Ac = A
        Bc = B

    Y, X = np.mgrid[:n, :n].astype(float)
    U = np.asarray(U, float).copy()
    V = np.asarray(V, float).copy()
    a2 = alpha * alpha

    for _ in range(iters):
        ya = Y - 0.5 * V
        xa = X - 0.5 * U
        yb = Y + 0.5 * V
        xb = X + 0.5 * U

        valid = ((xa >= 1.5) & (xa <= n - 2.5) &
                 (xb >= 1.5) & (xb <= n - 2.5) &
                 (ya >= 1.5) & (ya <= n - 2.5) &
                 (yb >= 1.5) & (yb <= n - 2.5)).astype(float)

        if order == 3:
            Aw = nd.map_coordinates(Ac, [ya, xa], order=3,
                                    prefilter=False, mode="mirror")
            Bw = nd.map_coordinates(Bc, [yb, xb], order=3,
                                    prefilter=False, mode="mirror")
        else:
            Aw = nd.map_coordinates(Ac, [ya, xa], order=1,
                                    mode="nearest")
            Bw = nd.map_coordinates(Bc, [yb, xb], order=1,
                                    mode="nearest")

        gxa = nd.map_coordinates(gxA, [ya, xa], order=1, mode="nearest")
        gya = nd.map_coordinates(gyA, [ya, xa], order=1, mode="nearest")
        gxb = nd.map_coordinates(gxB, [yb, xb], order=1, mode="nearest")
        gyb = nd.map_coordinates(gyB, [yb, xb], order=1, mode="nearest")

        r = Bw - Aw
        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)
        den = gx * gx + gy * gy + a2 * r * r + 0.02

        fu = -r * gx / den
        fv = -r * gy / den
        fu *= valid
        fv *= valid

        mag = np.hypot(fu, fv) + 1e-12
        fac = np.minimum(1.0, maxstep / mag)
        fu *= fac
        fv *= fac

        U = nd.gaussian_filter(U + fu, sigma_s, mode="nearest")
        V = nd.gaussian_filter(V + fv, sigma_s, mode="nearest")
        U = np.clip(U, -10.5, 10.5)
        V = np.clip(V, -10.5, 10.5)

    return U, V


def _up2(Uc, Vc, n):
    Y, X = np.mgrid[:n, :n].astype(float)
    yc = (Y - 0.5) / 2.0
    xc = (X - 0.5) / 2.0
    U = nd.map_coordinates(Uc, [yc, xc], order=1, mode="nearest") * 2.0
    V = nd.map_coordinates(Vc, [yc, xc], order=1, mode="nearest") * 2.0
    return U, V


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    cnt = 0.5 * (_count_particles(PA) + _count_particles(PB))
    dens = 100.0 * cnt / float(PA.size)
    sig_fine = float(np.clip(2.6 / np.sqrt(max(dens, 0.5)), 0.85, 2.5))

    # A centred 96 x 96 working window, preserving the exact central 10 x 10.
    A96 = PA[16:112, 16:112]
    B96 = PB[16:112, 16:112]

    A48 = A96.reshape(48, 2, 48, 2).mean(axis=(1, 3))
    B48 = B96.reshape(48, 2, 48, 2).mean(axis=(1, 3))
    A24 = A96.reshape(24, 4, 24, 4).mean(axis=(1, 3))
    B24 = B96.reshape(24, 4, 24, 4).mean(axis=(1, 3))

    u0, v0 = _global_init(A96, B96)

    U24 = np.full((24, 24), u0 / 4.0, float)
    V24 = np.full((24, 24), v0 / 4.0, float)

    sig_c = float(np.clip(sig_fine / 4.0, 0.70, 1.0))
    sig_m = float(np.clip(sig_fine / 2.0, 0.70, 1.30))

    U24, V24 = _demons(A24, B24, U24, V24, 10, sig_c,
                       0.45, 1.0, 0.45, 1)

    U48, V48 = _up2(U24, V24, 48)
    U48, V48 = _demons(A48, B48, U48, V48, 8, sig_m,
                       0.40, 1.0, 0.40, 1)

    U96, V96 = _up2(U48, V48, 96)
    U96, V96 = _demons(A96, B96, U96, V96, 8, sig_fine,
                       0.42, 1.0, 0.30, 3)

    u = float(np.mean(U96[43:53, 43:53]))
    v = float(np.mean(V96[43:53, 43:53]))

    if (not np.isfinite(u)) or (not np.isfinite(v)):
        return float(u0), float(v0)
    return float(np.clip(u, -10.5, 10.5)), float(np.clip(v, -10.5, 10.5))
