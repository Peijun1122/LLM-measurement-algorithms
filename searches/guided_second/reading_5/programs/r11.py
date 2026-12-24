import numpy as np
from scipy import ndimage as nd


def _prep(I, G, k0, n):
    r = (np.asarray(I[k0:k0 + n, k0:k0 + n], float) -
         np.asarray(G[k0:k0 + n, k0:k0 + n], float))
    return (nd.gaussian_filter(r, 0.80, mode='nearest') -
            nd.gaussian_filter(r, 2.50, mode='nearest'))


def _sub3(a, b, c):
    den = a - 2.0 * b + c
    if den >= -1e-10:
        return 0.0
    return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))


def _corr_shift(aw, b, R=11):
    n = aw.shape[0]
    c = n // 2
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(aw)) * np.fft.fft2(b)).real)
    S = C[c - R:c + R + 1, c - R:c + R + 1]
    iy, ix = np.unravel_index(np.argmax(S), S.shape)
    y = c - R + iy
    x = c - R + ix
    sx = _sub3(C[y, x - 1], C[y, x], C[y, x + 1]) if 0 < x < n - 1 else 0.0
    sy = _sub3(C[y - 1, x], C[y, x], C[y + 1, x]) if 0 < y < n - 1 else 0.0
    return float(x - c + sx), float(y - c + sy)


def _global_shift(a, b):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    c = (n - 1) / 2.0
    W = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * 21.0 ** 2))
    uf, vf = _corr_shift(a * W, b)
    ur, vr = _corr_shift(b * W, a)
    return (float(np.clip(0.5 * (uf - ur), -11.0, 11.0)),
            float(np.clip(0.5 * (vf - vr), -11.0, 11.0)))


def _count_peaks(p, half=26.0):
    n = p.shape[0]
    sm = nd.gaussian_filter(p, 0.90, mode='nearest')
    med = float(np.median(sm))
    mad = 1.4826 * float(np.median(np.abs(sm - med))) + 1e-12
    hi = max(float(np.percentile(sm, 99.5)) - med, 0.0)
    thr = med + max(3.0 * mad, 0.12 * hi, 1e-10)
    loc = nd.maximum_filter(sm, size=3, mode='nearest')
    m = (sm == loc) & (sm > thr)
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n]
    box = (np.abs(X - c) <= half) & (np.abs(Y - c) <= half)
    cnt = int(np.count_nonzero(m & box))
    area = float(np.count_nonzero(box)) + 1e-12
    return 100.0 * cnt / area


def _density(pA, pB):
    return float(np.clip(0.5 * (_count_peaks(pA) + _count_peaks(pB)),
                         0.5, 16.0))


def _down(a):
    a = nd.gaussian_filter(a, 0.60, mode='nearest')
    h, w = a.shape
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] +
                   a[0::2, 1::2] + a[1::2, 1::2])


def _up(u):
    # Low pixel j is centred at high coordinate 2*j + 0.5.
    n = u.shape[0]
    N = 2 * n
    Y, X = np.mgrid[:N, :N].astype(float)
    sy = (Y - 0.5) * 0.5
    sx = (X - 0.5) * 0.5
    out = nd.map_coordinates(u, [sy, sx], order=1, mode='nearest')
    return 2.0 * out


def _run_const(a, b, u0, v0, sig_t, sig_s, iters,
               clip_step, clip_max, order=1):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    u = np.asarray(u0, float).copy()
    v = np.asarray(v0, float).copy()

    if order == 3:
        af = nd.spline_filter(a, order=3, mode='nearest')
        bf = nd.spline_filter(b, order=3, mode='nearest')

    eps = 1e-12
    for _ in range(iters):
        yyA = Y - 0.5 * v
        xxA = X - 0.5 * u
        yyB = Y + 0.5 * v
        xxB = X + 0.5 * u

        if order == 3:
            Aw = nd.map_coordinates(af, [yyA, xxA], order=3,
                                    mode='nearest', prefilter=False)
            Bw = nd.map_coordinates(bf, [yyB, xxB], order=3,
                                    mode='nearest', prefilter=False)
        else:
            Aw = nd.map_coordinates(a, [yyA, xxA], order=1, mode='nearest')
            Bw = nd.map_coordinates(b, [yyB, xxB], order=1, mode='nearest')

        r = Bw - Aw
        r = r - float(np.median(r))

        gya, gxa = np.gradient(Aw)
        gyb, gxb = np.gradient(Bw)
        Ix = 0.5 * (gxa + gxb)
        Iy = 0.5 * (gya + gyb)

        valid = ((xxA > 1.0) & (xxA < n - 2.0) &
                 (yyA > 1.0) & (yyA < n - 2.0) &
                 (xxB > 1.0) & (xxB < n - 2.0) &
                 (yyB > 1.0) & (yyB < n - 2.0))
        vf = valid.astype(float)

        mad = 1.4826 * float(np.median(np.abs(r)))
        std = float(np.std(r))
        scale = max(mad, 0.35 * std, 1e-7)
        wr = vf / (1.0 + (r / (3.6 * scale)) ** 2)

        gx2 = nd.gaussian_filter(wr * Ix * Ix, sig_t, mode='nearest')
        gxy = nd.gaussian_filter(wr * Ix * Iy, sig_t, mode='nearest')
        gy2 = nd.gaussian_filter(wr * Iy * Iy, sig_t, mode='nearest')
        bx = -nd.gaussian_filter(wr * Ix * r, sig_t, mode='nearest')
        by = -nd.gaussian_filter(wr * Iy * r, sig_t, mode='nearest')

        tr = gx2 + gy2
        lam = 0.030 * tr + 1e-9
        A11 = gx2 + lam
        A22 = gy2 + lam
        det = A11 * A22 - gxy * gxy
        det = np.where(det > 1e-16, det, 1e-16)

        du = (A22 * bx - gxy * by) / det
        dv = (A11 * by - gxy * bx) / det

        pos = tr[tr > 0]
        med_tr = float(np.median(pos)) if pos.size else 1.0
        cond = (gx2 * gy2 - gxy * gxy) / (tr * tr + eps)
        conf = (np.clip(tr / (med_tr + eps), 0.0, 3.0) *
                (0.05 + np.clip(cond, 0.0, 1.0)))

        csm = nd.gaussian_filter(conf, sig_s, mode='nearest') + eps
        du = nd.gaussian_filter(conf * du, sig_s, mode='nearest') / csm
        dv = nd.gaussian_filter(conf * dv, sig_s, mode='nearest') / csm

        du = np.clip(du, -clip_step, clip_step)
        dv = np.clip(dv, -clip_step, clip_step)
        u = np.clip(u + du, -clip_max, clip_max)
        v = np.clip(v + dv, -clip_max, clip_max)

        if max(float(np.max(np.abs(du))),
               float(np.max(np.abs(dv)))) < 0.006:
            break
    return u, v


def _mom6(F, s):
    # Moments of the Gaussian kernel in coordinates q=(t-x)/s.
    gx = np.gradient(F, axis=1)
    gy = np.gradient(F, axis=0)
    gxx = np.gradient(gx, axis=1)
    gyy = np.gradient(gy, axis=0)
    gxy = 0.5 * (np.gradient(gx, axis=0) + np.gradient(gy, axis=1))
    s2 = s * s
    return F, s * gx, s * gy, F + s2 * gxx, s2 * gxy, F + s2 * gyy


def _mom3(F, s):
    gx = np.gradient(F, axis=1)
    gy = np.gradient(F, axis=0)
    return F, s * gx, s * gy


def _run_affine(a, b, u0, v0, sig, sig_s, iters,
                clip_step, clip_max):
    # Symmetric midpoint Gauss-Newton. Each pixel's correction is the
    # constant term of a locally affine displacement inside its Gaussian
    # aperture. Affine slopes absorb shear/vorticity while pooling particles.
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    u = np.asarray(u0, float).copy()
    v = np.asarray(v0, float).copy()

    af = nd.spline_filter(a, order=3, mode='nearest')
    bf = nd.spline_filter(b, order=3, mode='nearest')
    eps = 1e-12

    for _ in range(iters):
        yyA = Y - 0.5 * v
        xxA = X - 0.5 * u
        yyB = Y + 0.5 * v
        xxB = X + 0.5 * u

        Aw = nd.map_coordinates(af, [yyA, xxA], order=3,
                                mode='nearest', prefilter=False)
        Bw = nd.map_coordinates(bf, [yyB, xxB], order=3,
                                mode='nearest', prefilter=False)

        valid = ((xxA > 1.0) & (xxA < n - 2.0) &
                 (yyA > 1.0) & (yyA < n - 2.0) &
                 (xxB > 1.0) & (xxB < n - 2.0) &
                 (yyB > 1.0) & (yyB < n - 2.0))

        r = Bw - Aw
        rv = r[valid]
        if rv.size > 10:
            r = r - float(np.median(rv))
        else:
            r = r - float(np.median(r))

        gya, gxa = np.gradient(Aw)
        gyb, gxb = np.gradient(Bw)
        Ix = 0.5 * (gxa + gxb)
        Iy = 0.5 * (gya + gyb)

        vf = valid.astype(float)
        mad = 1.4826 * float(np.median(np.abs(r[valid]))) if rv.size else 1e-7
        std = float(np.std(r[valid])) if rv.size else 1e-7
        scale = max(mad, 0.35 * std, 1e-7)
        # Mild robustness: preserve minority motion at shear layers.
        wr = vf / (1.0 + (r / (4.2 * scale)) ** 2)

        Fxx = nd.gaussian_filter(wr * Ix * Ix, sig, mode='nearest')
        Fxy = nd.gaussian_filter(wr * Ix * Iy, sig, mode='nearest')
        Fyy = nd.gaussian_filter(wr * Iy * Iy, sig, mode='nearest')
        Frx = nd.gaussian_filter(wr * Ix * r, sig, mode='nearest')
        Fry = nd.gaussian_filter(wr * Iy * r, sig, mode='nearest')

        A0, Ax, Ay, Axx, Axy, Ayy = _mom6(Fxx, sig)
        B0, Bx, By, Bxx, Bxy, Byy = _mom6(Fyy, sig)
        C0, Cx, Cy, Cxx, Cxy, Cyy = _mom6(Fxy, sig)
        R0, R1, R2 = _mom3(Frx, sig)
        S0, S1, S2 = _mom3(Fry, sig)

        H = np.zeros((n, n, 6, 6), float)
        # u-u block
        H[..., 0, 0] = A0
        H[..., 0, 1] = H[..., 1, 0] = Ax
        H[..., 0, 2] = H[..., 2, 0] = Ay
        H[..., 1, 1] = Axx
        H[..., 1, 2] = H[..., 2, 1] = Axy
        H[..., 2, 2] = Ayy
        # v-v block
        H[..., 3, 3] = B0
        H[..., 3, 4] = H[..., 4, 3] = Bx
        H[..., 3, 5] = H[..., 5, 3] = By
        H[..., 4, 4] = Bxx
        H[..., 4, 5] = H[..., 5, 4] = Bxy
        H[..., 5, 5] = Byy
        # cross block
        H[..., 0, 3] = H[..., 3, 0] = C0
        H[..., 0, 4] = H[..., 4, 0] = Cx
        H[..., 0, 5] = H[..., 5, 0] = Cy
        H[..., 1, 3] = H[..., 3, 1] = Cx
        H[..., 1, 4] = H[..., 4, 1] = Cxx
        H[..., 1, 5] = H[..., 5, 1] = Cxy
        H[..., 2, 3] = H[..., 3, 2] = Cy
        H[..., 2, 4] = H[..., 4, 2] = Cxy
        H[..., 2, 5] = H[..., 5, 2] = Cyy

        base = np.maximum(0.5 * (A0 + B0), 0.0) + 1e-12
        reg_t = 0.045 * base + 1e-8
        reg_s = 0.16 * base + 1e-8
        H[..., 0, 0] += reg_t
        H[..., 3, 3] += reg_t
        for q in (1, 2, 4, 5):
            H[..., q, q] += reg_s

        rhs = np.empty((n, n, 6), float)
        rhs[..., 0] = -R0
        rhs[..., 1] = -R1
        rhs[..., 2] = -R2
        rhs[..., 3] = -S0
        rhs[..., 4] = -S1
        rhs[..., 5] = -S2

        try:
            p = np.linalg.solve(H, rhs[..., None])[..., 0]
        except np.linalg.LinAlgError:
            p = np.zeros((n, n, 6), float)

        du = np.nan_to_num(p[..., 0], nan=0.0, posinf=0.0, neginf=0.0)
        dv = np.nan_to_num(p[..., 3], nan=0.0, posinf=0.0, neginf=0.0)

        tr = A0 + B0
        pos = tr[tr > 0]
        med_tr = float(np.median(pos)) if pos.size else 1.0
        cond = (A0 * B0 - C0 * C0) / (tr * tr + eps)
        conf = (np.clip(tr / (med_tr + eps), 0.0, 3.0) *
                (0.05 + np.clip(cond, 0.0, 1.0)))
        csm = nd.gaussian_filter(conf, sig_s, mode='nearest') + eps
        du = nd.gaussian_filter(conf * du, sig_s, mode='nearest') / csm
        dv = nd.gaussian_filter(conf * dv, sig_s, mode='nearest') / csm

        du = np.clip(du, -clip_step, clip_step)
        dv = np.clip(dv, -clip_step, clip_step)
        u = np.clip(u + du, -clip_max, clip_max)
        v = np.clip(v + dv, -clip_max, clip_max)

        if max(float(np.max(np.abs(du))),
               float(np.max(np.abs(dv)))) < 0.005:
            break
    return u, v


def estimate(A, B, G):
    # 96 x 96 crop centred exactly on global (63.5, 63.5).
    k0, n = 16, 96
    pA = _prep(A, G, k0, n)
    pB = _prep(B, G, k0, n)

    if float(np.std(pA)) + float(np.std(pB)) <= 1e-11:
        return 0.0, 0.0

    u0, v0 = _global_shift(pA, pB)

    dens = _density(pA, pB)
    sig_fine = float(np.clip(8.0 - 0.32 * dens, 4.2, 8.0))

    # Block-centred pyramid: 96 -> 48 -> 24, preserving target at centres.
    midA = _down(pA)
    midB = _down(pB)
    lowA = _down(midA)
    lowB = _down(midB)

    nl = lowA.shape[0]
    ul = np.full((nl, nl), u0 / 4.0, float)
    vl = np.full((nl, nl), v0 / 4.0, float)

    sig_l = max(1.35, 0.32 * sig_fine)
    ul, vl = _run_const(lowA, lowB, ul, vl,
                        sig_l, max(0.55, 0.22 * sig_l),
                        5, 1.5, 3.2, order=1)

    um = _up(ul)
    vm = _up(vl)

    sig_m = max(2.0, 0.60 * sig_fine)
    um, vm = _run_const(midA, midB, um, vm,
                        sig_m, max(0.70, 0.22 * sig_m),
                        4, 1.0, 6.2, order=1)

    uf = _up(um)
    vf = _up(vm)

    # Fine level: local affine model removes constant-aperture shear blur.
    uf, vf = _run_affine(pA, pB, uf, vf,
                         sig_fine,
                         max(0.65, 0.16 * sig_fine),
                         4, 0.75, 11.0)

    # Global central 10 x 10 is local 43:53 in this 96 crop.
    return (float(np.clip(np.mean(uf[43:53, 43:53]), -11.0, 11.0)),
            float(np.clip(np.mean(vf[43:53, 43:53]), -11.0, 11.0)))
