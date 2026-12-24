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


def _run_level(a, b, u_init, v_init, sigma, spacing, iters,
               clip_step, clip_max):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)

    pos = np.arange(0, n, spacing, dtype=int)
    ky = kx = pos.size

    u_anchor = np.asarray(u_init, float)[np.ix_(pos, pos)].copy()
    v_anchor = np.asarray(v_init, float)[np.ix_(pos, pos)].copy()

    af = nd.spline_filter(a, order=3, mode='nearest')
    bf = nd.spline_filter(b, order=3, mode='nearest')

    R = max(2, int(np.ceil(2.4 * sigma)))
    off = np.arange(-R, R + 1)
    oy, ox = np.meshgrid(off, off, indexing='ij')
    rr = oy * oy + ox * ox
    wp = np.exp(-rr / (2.0 * sigma * sigma)).ravel().astype(float)

    bx = (ox / (2.0 * sigma)).ravel()
    by = (oy / (2.0 * sigma)).ravel()
    Bcoef = np.stack([np.ones_like(bx), bx, by], axis=1)
    P = wp.size

    # Patch indices in padded coordinates.
    r_idx = pos[:, None] + R + off[None, :]
    c_idx = pos[:, None] + R + off[None, :]
    row_idx = r_idx[:, None, :, None]
    col_idx = c_idx[None, :, None, :]
    K = ky * kx

    u_full = nd.map_coordinates(u_anchor, [Y / spacing, X / spacing],
                                order=3, mode='nearest')
    v_full = nd.map_coordinates(v_anchor, [Y / spacing, X / spacing],
                                order=3, mode='nearest')

    for _ in range(iters):
        yyA = Y - 0.5 * v_full
        xxA = X - 0.5 * u_full
        yyB = Y + 0.5 * v_full
        xxB = X + 0.5 * u_full

        Aw = nd.map_coordinates(af, [yyA, xxA], order=3,
                                mode='nearest', prefilter=False)
        Bw = nd.map_coordinates(bf, [yyB, xxB], order=3,
                                mode='nearest', prefilter=False)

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

        mad = 1.4826 * float(np.median(np.abs(r)))
        std = float(np.std(r))
        scale = max(mad, 0.30 * std, 1e-7)
        wr = valid.astype(float) / (1.0 + (r / (3.0 * scale)) ** 2)

        pw = ((R, R), (R, R))
        rP = np.pad(r, pw, mode='constant')[row_idx, col_idx].reshape(K, P)
        gxP = np.pad(Ix, pw, mode='constant')[row_idx, col_idx].reshape(K, P)
        gyP = np.pad(Iy, pw, mode='constant')[row_idx, col_idx].reshape(K, P)
        wrP = np.pad(wr, pw, mode='constant')[row_idx, col_idx].reshape(K, P)

        wP = wrP * wp[None, :]
        sw = np.sqrt(np.maximum(wP, 0.0))

        J = np.empty((K, P, 6), dtype=float)
        J[:, :, 0:3] = gxP[:, :, None] * Bcoef[None, :, :]
        J[:, :, 3:6] = gyP[:, :, None] * Bcoef[None, :, :]

        Jw = J * sw[:, :, None]
        JwT = np.transpose(Jw, (0, 2, 1))
        H = np.matmul(JwT, Jw)
        rt = rP * sw
        rhs = -np.matmul(JwT, rt[:, :, None])[:, :, 0]

        base = 0.5 * (H[:, 0, 0] + H[:, 3, 3])
        ridge_c = 1.0e-3 * base + 1.0e-8
        ridge_s = 4.0e-2 * base + 1.0e-7

        H[:, 0, 0] += ridge_c
        H[:, 3, 3] += ridge_c
        for k in (1, 2, 4, 5):
            H[:, k, k] += ridge_s

        try:
            sol = np.linalg.solve(H, rhs[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            sol = np.zeros((K, 6), float)
            for q in range(K):
                sol[q] = np.linalg.lstsq(H[q], rhs[q], rcond=None)[0]

        du0 = np.nan_to_num(sol[:, 0], nan=0.0, posinf=0.0, neginf=0.0)
        dv0 = np.nan_to_num(sol[:, 3], nan=0.0, posinf=0.0, neginf=0.0)
        du0 = np.clip(du0, -clip_step, clip_step)
        dv0 = np.clip(dv0, -clip_step, clip_step)

        u_anchor += du0.reshape(ky, kx)
        v_anchor += dv0.reshape(ky, kx)
        u_anchor = np.clip(u_anchor, -clip_max, clip_max)
        v_anchor = np.clip(v_anchor, -clip_max, clip_max)

        u_full = nd.map_coordinates(u_anchor, [Y / spacing, X / spacing],
                                    order=3, mode='nearest')
        v_full = nd.map_coordinates(v_anchor, [Y / spacing, X / spacing],
                                    order=3, mode='nearest')

        if max(float(np.max(np.abs(du0))),
               float(np.max(np.abs(dv0)))) < 0.006:
            break

    return u_full, v_full


def estimate(A, B, G):
    pA = _prep(A, G)
    pB = _prep(B, G)

    k0, nc = 16, 96
    a = pA[k0:k0 + nc, k0:k0 + nc]
    b = pB[k0:k0 + nc, k0:k0 + nc]

    if float(np.std(a)) + float(np.std(b)) <= 1e-10:
        return 0.0, 0.0

    u0, v0 = _global_shift(a, b)
    dens = _density_estimate(0.5 * (a + b))
    sig_fine = float(np.clip(7.5 - 0.33 * dens, 4.0, 7.5))

    midA = nd.gaussian_filter(a, 0.60)[::2, ::2]
    midB = nd.gaussian_filter(b, 0.60)[::2, ::2]
    lowA = nd.gaussian_filter(midA, 0.60)[::2, ::2]
    lowB = nd.gaussian_filter(midB, 0.60)[::2, ::2]

    nlow = lowA.shape[0]
    ul = np.full((nlow, nlow), u0 / 4.0, float)
    vl = np.full((nlow, nlow), v0 / 4.0, float)

    ul, vl = _run_level(
        lowA, lowB, ul, vl,
        sigma=max(1.0, sig_fine / 4.0),
        spacing=2, iters=5, clip_step=1.6, clip_max=3.0
    )

    um = nd.zoom(ul, 2.0, order=1) * 2.0
    vm = nd.zoom(vl, 2.0, order=1) * 2.0

    um, vm = _run_level(
        midA, midB, um, vm,
        sigma=max(1.7, sig_fine / 2.0),
        spacing=4, iters=4, clip_step=1.1, clip_max=5.8
    )

    uf = nd.zoom(um, 2.0, order=1) * 2.0
    vf = nd.zoom(vm, 2.0, order=1) * 2.0

    uf, vf = _run_level(
        a, b, uf, vf,
        sigma=sig_fine,
        spacing=8, iters=4, clip_step=0.75, clip_max=11.0
    )

    # Central 10 x 10 pixels of the 128 window are local 43:53.
    return float(np.mean(uf[43:53, 43:53])), float(np.mean(vf[43:53, 43:53]))
