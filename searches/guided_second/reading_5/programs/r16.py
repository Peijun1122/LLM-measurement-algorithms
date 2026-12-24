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
    local_d = 100.0 * float(lm[int(round(c)), int(round(c))])
    return 0.65 * local_d + 0.35 * global_d


def _run_level(a, b, u_init, v_init, sigma_tensor, sigma_smooth,
               iters, clip_step, order=1, rob=3.0):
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
        else:
            r = r - float(np.median(r))

        gya, gxa = np.gradient(Aw)
        gyb, gxb = np.gradient(Bw)
        Ix = 0.5 * (gxa + gxb)
        Iy = 0.5 * (gya + gyb)

        vf = valid.astype(float)
        if rv.size > 10:
            rr = r[valid]
            mad = 1.4826 * float(np.median(np.abs(rr)))
            std = float(np.std(rr))
        else:
            mad = 1.4826 * float(np.median(np.abs(r)))
            std = float(np.std(r))
        scale = max(mad, 0.30 * std, 1e-7)
        wr = vf / (1.0 + (r / (rob * scale)) ** 2)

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


def _mom_full(Q, sig):
    q0 = nd.gaussian_filter(Q, sig, mode='nearest')
    gx = np.gradient(q0, axis=1)
    gy = np.gradient(q0, axis=0)
    gxx = np.gradient(gx, axis=1)
    gxy = np.gradient(gx, axis=0)
    gyy = np.gradient(gy, axis=0)
    s2 = sig * sig
    s4 = s2 * s2
    return (q0, s2 * gx, s2 * gy,
            s4 * gxx + s2 * q0, s4 * gxy, s4 * gyy + s2 * q0)


def _mom_vec(Q, sig):
    q0 = nd.gaussian_filter(Q, sig, mode='nearest')
    gx = np.gradient(q0, axis=1)
    gy = np.gradient(q0, axis=0)
    s2 = sig * sig
    return q0, s2 * gx, s2 * gy


def _s3_slice(M, sl):
    m0, mx, my, mxx, mxy, myy = (m[sl, sl] for m in M)
    S = np.empty(m0.shape + (3, 3), float)
    S[..., 0, 0] = m0
    S[..., 0, 1] = S[..., 1, 0] = mx
    S[..., 0, 2] = S[..., 2, 0] = my
    S[..., 1, 1] = mxx
    S[..., 1, 2] = S[..., 2, 1] = mxy
    S[..., 2, 2] = myy
    return S.reshape(-1, 3, 3)


def _v3_slice(M, sl):
    m0, mx, my = (m[sl, sl] for m in M)
    return np.stack([m0, mx, my], axis=-1).reshape(-1, 3)


def _affine_delta(a, b, u, v, sig, sig_smooth, rob=3.8, clip_step=0.9):
    # a,b,u,v are 64x64 around the centre.  Solve anchors only in the
    # central 32x32, returned as (du,dv) of shape 32x32.
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    af = nd.spline_filter(a, order=3, mode='nearest')
    bf = nd.spline_filter(b, order=3, mode='nearest')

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
    if rv.size > 10:
        rr = r[valid]
        mad = 1.4826 * float(np.median(np.abs(rr)))
        std = float(np.std(rr))
    else:
        mad = 1.4826 * float(np.median(np.abs(r)))
        std = float(np.std(r))
    scale = max(mad, 0.30 * std, 1e-7)
    wr = vf / (1.0 + (r / (rob * scale)) ** 2)

    QA = wr * Ix * Ix
    QB = wr * Ix * Iy
    QC = wr * Iy * Iy
    RU = -wr * Ix * r
    RV = -wr * Iy * r

    MA = _mom_full(QA, sig)
    MB = _mom_full(QB, sig)
    MC = _mom_full(QC, sig)
    MRU = _mom_vec(RU, sig)
    MRV = _mom_vec(RV, sig)

    sl = slice(16, 48)                 # central 32x32 anchors
    SA = _s3_slice(MA, sl)
    SB = _s3_slice(MB, sl)
    SC = _s3_slice(MC, sl)
    rU = _v3_slice(MRU, sl)
    rV = _v3_slice(MRV, sl)

    N = SA.shape[0]
    H = np.zeros((N, 6, 6), float)
    H[:, 0:3, 0:3] = SA
    H[:, 0:3, 3:6] = SB
    H[:, 3:6, 0:3] = SB
    H[:, 3:6, 3:6] = SC

    rhs = np.empty((N, 6), float)
    rhs[:, 0:3] = rU
    rhs[:, 3:6] = rV

    trace = SA[:, 0, 0] + SC[:, 0, 0]
    lam = 0.012 * trace + 1e-10
    for q in range(6):
        H[:, q, q] += lam

    sol = np.linalg.solve(H, rhs[..., None])[..., 0]
    du_raw = sol[:, 0].reshape(32, 32)
    dv_raw = sol[:, 3].reshape(32, 32)
    du_raw = np.where(np.isfinite(du_raw), du_raw, 0.0)
    dv_raw = np.where(np.isfinite(dv_raw), dv_raw, 0.0)
    du_raw = np.clip(du_raw, -2.0, 2.0)
    dv_raw = np.clip(dv_raw, -2.0, 2.0)

    pos = trace[trace > 0]
    if pos.size:
        med_tr = float(np.median(pos))
        q20 = float(np.percentile(pos, 20))
    else:
        med_tr, q20 = 1.0, 0.0
    slope = max(med_tr - q20, 0.18 * med_tr, 1e-9)
    cond = (SA[:, 0, 0] * SC[:, 0, 0] - SB[:, 0, 0] ** 2) / (trace * trace + 1e-12)
    conf = (np.clip((trace - q20) / slope, 0.0, 3.0) *
            (0.08 + np.clip(cond, 0.0, 1.0))).reshape(32, 32)

    csm = nd.gaussian_filter(conf, sig_smooth, mode='nearest') + 1e-12
    dus = nd.gaussian_filter(conf * du_raw, sig_smooth, mode='nearest') / csm
    dvs = nd.gaussian_filter(conf * dv_raw, sig_smooth, mode='nearest') / csm
    dus = np.clip(dus, -clip_step, clip_step)
    dvs = np.clip(dvs, -clip_step, clip_step)
    return dus, dvs


def estimate(A, B, G):
    # 96 x 96 crop centred exactly on global (63.5, 63.5).
    pA = _prep(A, G, 16, 96)
    pB = _prep(B, G, 16, 96)

    if float(np.std(pA)) + float(np.std(pB)) <= 1e-11:
        return 0.0, 0.0

    u0, v0 = _global_shift(pA, pB)

    # Count particles independently in A and B; this does not change when
    # the same particles move apart, so the aperture is motion-independent.
    dens = 0.5 * (_density_one(pA) + _density_one(pB))
    dens = float(np.clip(dens, 0.35, 16.0))
    sig_base = float(np.clip(8.0 - 0.34 * dens, 4.0, 8.0))

    midA = _down(pA)
    midB = _down(pB)
    lowA = _down(midA)
    lowB = _down(midB)

    nl = lowA.shape[0]
    ul = np.full((nl, nl), u0 / 4.0, float)
    vl = np.full((nl, nl), v0 / 4.0, float)

    sig_c = max(1.8, 0.50 * sig_base)
    ul, vl = _run_level(lowA, lowB, ul, vl, sig_c,
                        max(0.75, 0.28 * sig_c), 6, 1.8,
                        order=1, rob=3.0)

    um = _up(ul)
    vm = _up(vl)

    sig_m = max(2.5, 0.70 * sig_base)
    um, vm = _run_level(midA, midB, um, vm, sig_m,
                        max(0.90, 0.30 * sig_m), 4, 1.2,
                        order=1, rob=3.0)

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
    sig_s = max(0.90, 0.29 * sig_fine)
    uf_c, vf_c = _run_level(
        pA[k:96 - k, k:96 - k], pB[k:96 - k, k:96 - k],
        uf_c, vf_c, sig_fine, sig_s, 3, 0.75,
        order=3, rob=3.1)

    # One symmetric local-affine intercept refinement around the centre.
    # In the 80x80 fine field the central 64x64 is 8:72; its central 32
    # anchor region is 16:48, and the final 10x10 is 27:37 there.
    sig_aff = float(np.clip(max(1.10 * sig_fine, 10.0 / np.sqrt(dens)),
                            4.5, 9.5))
    sig_aff_s = max(0.90, 0.24 * sig_aff)
    du_a, dv_a = _affine_delta(
        pA[16:80, 16:80], pB[16:80, 16:80],
        uf_c[8:72, 8:72], vf_c[8:72, 8:72],
        sig_aff, sig_aff_s, rob=3.8, clip_step=0.9)

    # Base central 10x10 is 35:45 in the 80x80 field.
    # In the 32-anchor correction, that is 11:21.
    ub = uf_c[35:45, 35:45] + du_a[11:21, 11:21]
    vb = vf_c[35:45, 35:45] + dv_a[11:21, 11:21]

    return (float(np.clip(np.mean(ub), -11.0, 11.0)),
            float(np.clip(np.mean(vb), -11.0, 11.0)))
