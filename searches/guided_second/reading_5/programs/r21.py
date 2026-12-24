import numpy as np
from scipy import ndimage as nd


def _prep(I, G, k0=16, n=96):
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
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aw)) * np.fft.fft2(b)).real)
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
    return (float(np.clip(0.5 * (uf - ur), -11.0, 11.0)),
            float(np.clip(0.5 * (vf - vr), -11.0, 11.0)))


def _down(a):
    a = nd.gaussian_filter(a, 0.60, mode='nearest')
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] +
                   a[0::2, 1::2] + a[1::2, 1::2])


def _up(u):
    n = u.shape[0]
    N = 2 * n
    Y, X = np.mgrid[:N, :N].astype(float)
    sy = (Y - 0.5) * 0.5
    sx = (X - 0.5) * 0.5
    return 2.0 * nd.map_coordinates(u, [sy, sx], order=1, mode='nearest')


def _density_one(p):
    n = p.shape[0]
    sm = nd.gaussian_filter(p, 0.90, mode='nearest')
    med = float(np.median(sm))
    mad = 1.4826 * float(np.median(np.abs(sm - med))) + 1e-12
    loc = nd.maximum_filter(sm, size=3, mode='nearest')
    m = (sm == loc) & (sm > med + 2.7 * mad)
    m[0, :] = m[-1, :] = False
    m[:, 0] = m[:, -1] = False

    global_d = 100.0 * float(np.count_nonzero(m)) / float(n * n)
    c = (n - 1) / 2.0
    lm = nd.gaussian_filter(m.astype(float), 14.0, mode='nearest')
    iy = int(np.floor(c))
    local_d = 100.0 * 0.5 * float(lm[iy, iy] + lm[iy + 1, iy + 1])
    return 0.65 * local_d + 0.35 * global_d


def _run_level(a, b, u_init, v_init, sigma_tensor, sigma_smooth,
               iters, clip_step, order=1, rob=None):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    u = np.asarray(u_init, float).copy()
    v = np.asarray(v_init, float).copy()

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

        valid = ((xxA > 1.0) & (xxA < n - 2.0) &
                 (yyA > 1.0) & (yyA < n - 2.0) &
                 (xxB > 1.0) & (xxB < n - 2.0) &
                 (yyB > 1.0) & (yyB < n - 2.0))

        r = Bw - Aw
        rv = r[valid]
        if rv.size > 10:
            r = r - float(np.median(rv))
            rr = r[valid]
        else:
            r = r - float(np.median(r))
            rr = r.ravel()

        gya, gxa = np.gradient(Aw)
        gyb, gxb = np.gradient(Bw)
        Ix = 0.5 * (gxa + gxb)
        Iy = 0.5 * (gya + gyb)

        wr = valid.astype(float)
        if rob is not None and rr.size > 10:
            mad = 1.4826 * float(np.median(np.abs(rr)))
            std = float(np.std(rr))
            scale = max(mad, 0.30 * std, 1e-7)
            wr = wr / (1.0 + (r / (rob * scale)) ** 2)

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

        pos = tr[tr > 0]
        if pos.size:
            med_tr = float(np.median(pos))
            q20 = float(np.percentile(pos, 20))
        else:
            med_tr, q20 = 1.0, 0.0
        slope = max(med_tr - q20, 0.18 * med_tr, 1e-9)
        cond = (gx2 * gy2 - gxy * gxy) / (tr * tr + eps)
        conf = (np.clip((tr - q20) / slope, 0.0, 3.0) *
                (0.08 + np.clip(cond, 0.0, 1.0)))

        csm = nd.gaussian_filter(conf, sigma_smooth, mode='nearest') + eps
        du = nd.gaussian_filter(conf * du, sigma_smooth, mode='nearest') / csm
        dv = nd.gaussian_filter(conf * dv, sigma_smooth, mode='nearest') / csm

        du = np.clip(du, -clip_step, clip_step)
        dv = np.clip(dv, -clip_step, clip_step)
        u = np.clip(u + du, -11.0, 11.0)
        v = np.clip(v + dv, -11.0, 11.0)

        if max(float(np.max(np.abs(du))),
               float(np.max(np.abs(dv)))) < 0.007:
            break

    return u, v


def estimate(A, B, G):
    pA = _prep(A, G, 16, 96)
    pB = _prep(B, G, 16, 96)

    if float(np.std(pA)) + float(np.std(pB)) <= 1e-11:
        return 0.0, 0.0

    u0, v0 = _global_shift(pA, pB)

    dens = 0.5 * (_density_one(pA) + _density_one(pB))
    dens = float(np.clip(dens, 0.4, 16.0))
    sig_base = float(np.clip(8.0 - 0.34 * dens, 4.0, 8.0))

    midA = _down(pA)
    midB = _down(pB)
    lowA = _down(midA)
    lowB = _down(midB)

    nl = lowA.shape[0]
    ul = np.full((nl, nl), u0 / 4.0, float)
    vl = np.full((nl, nl), v0 / 4.0, float)

    sparse = dens < 3.6

    # In sparse/dim windows robust rejection stabilises every scale.
    # In denser windows do not let the coarse/mid robust weights commit the
    # solver to the dominant motion before a shear layer is resolved.
    sig_c = max(1.8, 0.50 * sig_base)
    ul, vl = _run_level(lowA, lowB, ul, vl, sig_c,
                        max(0.75, 0.28 * sig_c), 6, 1.8,
                        order=1, rob=(3.0 if sparse else None))

    um = _up(ul)
    vm = _up(vl)

    sig_m = max(2.5, 0.70 * sig_base)
    if sparse:
        um, vm = _run_level(midA, midB, um, vm, sig_m,
                            max(0.90, 0.30 * sig_m), 4, 1.2,
                            order=1, rob=3.8)
        sh_hi = 0.0
        fine_rob = 8.0
    else:
        um, vm = _run_level(midA, midB, um, vm, sig_m,
                            max(0.90, 0.30 * sig_m), 4, 1.2,
                            order=1, rob=None)

        gxu0, gxv0 = np.gradient(um)
        gyu0, gyv0 = np.gradient(vm)
        gm0 = np.sqrt(gxu0 * gxu0 + gyu0 * gyu0 +
                      gxv0 * gxv0 + gyv0 * gyv0)
        sh_hi = float(np.percentile(gm0[17:32, 17:32], 85))

        if sh_hi < 0.20:
            # Nearly uniform dense flow: gentle robust rejection removes
            # unmatched/noisy particles without suppressing another branch.
            um, vm = _run_level(midA, midB, um, vm, sig_m,
                                max(0.90, 0.30 * sig_m), 3, 0.80,
                                order=1, rob=8.0)
            fine_rob = float(np.clip(8.0 + 45.0 * max(sh_hi - 0.05, 0.0),
                                     8.0, 15.0))
        else:
            fine_rob = None

    gxu, gxv = np.gradient(um)
    gyu, gyv = np.gradient(vm)
    gm = np.sqrt(gxu * gxu + gyu * gyu + gxv * gxv + gyv * gyv)
    sh = float(np.percentile(gm[17:32, 17:32], 70)) if gm.size else 0.0
    fac = float(np.clip(1.0 / (1.0 + 1.5 * sh), 0.65, 1.0))
    sig_fine = max(3.2, sig_base * fac)

    uf = _up(um)
    vf = _up(vm)

    k = 8
    uf_c = uf[k:96 - k, k:96 - k]
    vf_c = vf[k:96 - k, k:96 - k]

    if fine_rob is None:
        # Preserve sharp shear/vorticity: smaller correction smoothing and
        # no redescending reweighting of the minority motion.
        sig_s = max(0.72, 0.24 * sig_fine)
    else:
        sig_s = max(0.90, 0.29 * sig_fine)

    uf_c, vf_c = _run_level(
        pA[k:96 - k, k:96 - k], pB[k:96 - k, k:96 - k],
        uf_c, vf_c, sig_fine, sig_s, 4, 0.75,
        order=3, rob=fine_rob)

    return (float(np.clip(np.mean(uf_c[35:45, 35:45]), -11.0, 11.0)),
            float(np.clip(np.mean(vf_c[35:45, 35:45]), -11.0, 11.0)))
