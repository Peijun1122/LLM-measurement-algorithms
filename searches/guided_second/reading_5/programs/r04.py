import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    r = np.asarray(I, float) - np.asarray(G, float)
    return nd.gaussian_filter(r, 0.80) - nd.gaussian_filter(r, 2.50)


def _sub3(a, b, c):
    den = a - 2.0 * b + c
    if den >= -1e-10:
        return 0.0
    return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))


def _corr_shift(aw, b, R=11):
    n = aw.shape[0]
    c = n // 2
    Fa = np.fft.fft2(aw)
    Fb = np.fft.fft2(b)
    C = np.fft.fftshift(np.fft.ifft2(np.conj(Fa) * Fb).real)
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
    W = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * 22.0 ** 2))
    uf, vf = _corr_shift(a * W, b)
    ur, vr = _corr_shift(b * W, a)
    u = 0.5 * (uf - ur)
    v = 0.5 * (vf - vr)
    return float(np.clip(u, -11.0, 11.0)), float(np.clip(v, -11.0, 11.0))


def _density_estimate(p):
    n = p.shape[0]
    sm = nd.gaussian_filter(p, 1.0)
    med = float(np.median(sm))
    mad = 1.4826 * float(np.median(np.abs(sm - med))) + 1e-9
    loc = nd.maximum_filter(sm, size=3, mode='nearest')
    m = (sm == loc) & (sm > med + 2.8 * mad)
    m[0, :] = m[-1, :] = False
    m[:, 0] = m[:, -1] = False
    cnt = int(np.count_nonzero(m))
    return 100.0 * cnt / float(n * n)


def _run_level(a, b, u, v, sigma_tensor, sigma_smooth, iters, clip_step):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)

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

        r = Bw - Aw
        rm = float(np.median(r))
        r = r - rm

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
        scale = max(mad, 0.30 * std, 1e-7)
        wr = vf / (1.0 + (r / (3.0 * scale)) ** 2)

        gx2 = nd.gaussian_filter(wr * Ix * Ix, sigma_tensor, mode='nearest')
        gxy = nd.gaussian_filter(wr * Ix * Iy, sigma_tensor, mode='nearest')
        gy2 = nd.gaussian_filter(wr * Iy * Iy, sigma_tensor, mode='nearest')
        bx = -nd.gaussian_filter(wr * Ix * r, sigma_tensor, mode='nearest')
        by = -nd.gaussian_filter(wr * Iy * r, sigma_tensor, mode='nearest')

        tr = gx2 + gy2
        lam = 0.025 * tr + 1e-9
        A11 = gx2 + lam
        A22 = gy2 + lam
        det = A11 * A22 - gxy * gxy
        det = np.where(det > 1e-16, det, 1e-16)

        du = (A22 * bx - gxy * by) / det
        dv = (A11 * by - gxy * bx) / det

        # confidence combines gradient energy and aperture conditioning
        med_tr = float(np.median(tr[tr > 0])) if np.any(tr > 0) else 1.0
        cond = (gx2 * gy2 - gxy * gxy) / (tr * tr + eps)
        conf = np.clip(tr / (med_tr + eps), 0.0, 3.0) * (0.05 + np.clip(cond, 0.0, 1.0))

        csm = nd.gaussian_filter(conf, sigma_smooth, mode='nearest') + eps
        du = nd.gaussian_filter(conf * du, sigma_smooth, mode='nearest') / csm
        dv = nd.gaussian_filter(conf * dv, sigma_smooth, mode='nearest') / csm

        du = np.clip(du, -clip_step, clip_step)
        dv = np.clip(dv, -clip_step, clip_step)

        u = u + du
        v = v + dv

        # keep the field in a physically reasonable range
        u = np.clip(u, -11.0, 11.0)
        v = np.clip(v, -11.0, 11.0)

        if max(float(np.max(np.abs(du))), float(np.max(np.abs(dv)))) < 0.008:
            break

    return u, v


def estimate(A, B, G):
    # 96 x 96 crop centred exactly on (63.5, 63.5)
    k0, nc = 16, 96
    pA = _prep(A, G)[k0:k0 + nc, k0:k0 + nc]
    pB = _prep(B, G)[k0:k0 + nc, k0:k0 + nc]

    sa = float(np.std(pA)) + float(np.std(pB)) + 1e-12
    if sa <= 1e-10:
        return 0.0, 0.0

    u0, v0 = _global_shift(pA, pB)

    dens = _density_estimate(0.5 * (pA + pB))
    sig_fine = float(np.clip(7.4 - 0.34 * dens, 4.0, 7.4))

    # pyramid: 96 -> 48 -> 24
    midA = nd.gaussian_filter(pA, 0.60)[::2, ::2]
    midB = nd.gaussian_filter(pB, 0.60)[::2, ::2]
    lowA = nd.gaussian_filter(midA, 0.60)[::2, ::2]
    lowB = nd.gaussian_filter(midB, 0.60)[::2, ::2]

    nlow = lowA.shape[0]
    u = np.full((nlow, nlow), u0 / 4.0, float)
    v = np.full((nlow, nlow), v0 / 4.0, float)

    # coarse: large physical aperture, modest smoothing
    sig_c = max(1.8, 0.50 * sig_fine)
    u, v = _run_level(lowA, lowB, u, v, sig_c,
                      max(0.75, 0.28 * sig_c), 7, 1.8)

    u = nd.zoom(u, 2.0, order=1) * 2.0
    v = nd.zoom(v, 2.0, order=1) * 2.0

    sig_m = max(2.5, 0.70 * sig_fine)
    u, v = _run_level(midA, midB, u, v, sig_m,
                      max(0.90, 0.30 * sig_m), 5, 1.2)

    u = nd.zoom(u, 2.0, order=1) * 2.0
    v = nd.zoom(v, 2.0, order=1) * 2.0

    u, v = _run_level(pA, pB, u, v, sig_fine,
                      max(1.0, 0.32 * sig_fine), 4, 0.75)

    # central 10 x 10 pixels of the 128 window map to 43:53 here
    ca = u[43:53, 43:53]
    cb = v[43:53, 43:53]
    return float(np.mean(ca)), float(np.mean(cb))
