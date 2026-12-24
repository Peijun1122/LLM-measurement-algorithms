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
               iters, clip_step, order=1, rob=None, ret_conf=False):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    u = np.asarray(u_init, float).copy()
    v = np.asarray(v_init, float).copy()

    if order == 3:
        af = nd.spline_filter(a, order=3, mode='nearest')
        bf = nd.spline_filter(b, order=3, mode='nearest')

    eps = 1e-12
    csm = np.ones((n, n), float)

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

    if ret_conf:
        return u, v, csm
    return u, v


def _pool_quadratic(field, conf, sf):
    n = field.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[:n, :n].astype(float)
    x = xx - c
    y = yy - c

    cp = conf[conf > 0]
    if cp.size:
        medc = float(np.median(cp)) + 1e-12
    else:
        medc = 1.0
    rel = conf / (conf + 0.60 * medc)

    r2 = x * x + y * y
    w = np.exp(-r2 / (2.0 * sf * sf)) * rel
    w[r2 > (2.9 * sf) ** 2] = 0.0
    sw = float(w.sum())
    if sw <= 1e-8:
        return float(np.mean(field[35:45, 35:45])), 1.0

    S = 10.0
    Xn = x / S
    Yn = y / S
    B = np.stack([np.ones_like(Xn), Xn, Yn,
                  Xn * Xn, Xn * Yn, Yn * Yn], axis=-1).reshape(-1, 6)
    wv = w.ravel()
    fv = field.ravel()

    M = (B * wv[:, None]).T @ B
    trM = float(np.trace(M))
    M = M + np.eye(6) * (1e-6 * max(trM, 1e-9) + 1e-10)
    rhs = B.T @ (wv * fv)
    try:
        coef = np.linalg.solve(M, rhs)
    except np.linalg.LinAlgError:
        return float(np.mean(field[35:45, 35:45])), 1.0

    pred = B @ coef
    res = float(np.sqrt(np.sum(wv * (fv - pred) ** 2) / sw))

    # Average of the fitted quadratic over the central 10x10 pixels.
    # Mean square offset of those 10 pixel centres is 8.25 px^2.
    fitted = float(coef[0] + (coef[3] + coef[5]) * (8.25 / (S * S)))
    return fitted, res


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

    sig_c = max(1.8, 0.50 * sig_base)
    ul, vl = _run_level(lowA, lowB, ul, vl, sig_c,
                        max(0.75, 0.28 * sig_c), 6, 1.8,
                        order=1, rob=3.0)

    um = _up(ul)
    vm = _up(vl)

    sig_m = max(2.5, 0.70 * sig_base)
    um, vm = _run_level(midA, midB, um, vm, sig_m,
                        max(0.90, 0.30 * sig_m), 4, 1.2,
                        order=1, rob=3.8)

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

    uf_c, vf_c, conf_f = _run_level(
        pA[k:96 - k, k:96 - k], pB[k:96 - k, k:96 - k],
        uf_c, vf_c, sig_fine, sig_s, 5, 0.75,
        order=3, rob=8.0, ret_conf=True)

    base_u = float(np.mean(uf_c[35:45, 35:45]))
    base_v = float(np.mean(vf_c[35:45, 35:45]))

    # Pool the resolved field over a wider, smooth region.  The width follows
    # the already shear-adaptive aperture, and residual-gated blending keeps
    # sharp shear layers on the local solver result.
    sf = float(np.clip(1.50 * sig_fine, 6.5, 12.5))
    fit_u, res_u = _pool_quadratic(uf_c, conf_f, sf)
    fit_v, res_v = _pool_quadratic(vf_c, conf_f, sf)

    au = 0.65 / (1.0 + (res_u / 0.35) ** 2)
    av = 0.65 / (1.0 + (res_v / 0.35) ** 2)
    du = float(np.clip(fit_u - base_u, -0.45, 0.45))
    dv = float(np.clip(fit_v - base_v, -0.45, 0.45))

    u_out = float(np.clip(base_u + au * du, -11.0, 11.0))
    v_out = float(np.clip(base_v + av * dv, -11.0, 11.0))
    return u_out, v_out
