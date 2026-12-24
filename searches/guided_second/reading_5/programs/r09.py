import numpy as np
from scipy import ndimage as nd
from scipy import optimize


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
    W = np.exp(-((X - c) ** 2 + (Y - c) ** 2) / (2.0 * 21.0 ** 2))
    uf, vf = _corr_shift(a * W, b)
    ur, vr = _corr_shift(b * W, a)
    return (float(np.clip(0.5 * (uf - ur), -11.0, 11.0)),
            float(np.clip(0.5 * (vf - vr), -11.0, 11.0)))


def _density_estimate(p):
    n = p.shape[0]
    sm = nd.gaussian_filter(p, 1.0, mode='nearest')
    med = float(np.median(sm))
    mad = 1.4826 * float(np.median(np.abs(sm - med))) + 1e-9
    loc = nd.maximum_filter(sm, size=3, mode='nearest')
    m = (sm == loc) & (sm > med + 2.8 * mad)
    m[0, :] = m[-1, :] = False
    m[:, 0] = m[:, -1] = False
    return 100.0 * float(np.count_nonzero(m)) / float(n * n)


def _run_level(a, b, u, v, sigma_tensor, sigma_smooth,
               iters, clip_step, clip_max, order=1):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)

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

        pos = tr[tr > 0]
        med_tr = float(np.median(pos)) if pos.size else 1.0
        cond = (gx2 * gy2 - gxy * gxy) / (tr * tr + eps)
        conf = np.clip(tr / (med_tr + eps), 0.0, 3.0) * (0.05 + np.clip(cond, 0.0, 1.0))

        csm = nd.gaussian_filter(conf, sigma_smooth, mode='nearest') + eps
        du = nd.gaussian_filter(conf * du, sigma_smooth, mode='nearest') / csm
        dv = nd.gaussian_filter(conf * dv, sigma_smooth, mode='nearest') / csm

        du = np.clip(du, -clip_step, clip_step)
        dv = np.clip(dv, -clip_step, clip_step)
        u = np.clip(u + du, -clip_max, clip_max)
        v = np.clip(v + dv, -clip_max, clip_max)

        if max(float(np.max(np.abs(du))), float(np.max(np.abs(dv)))) < 0.007:
            break
    return u, v


def _peaks(p, cx, cy, rad):
    n = p.shape[0]
    sm = nd.gaussian_filter(p, 0.90, mode='nearest')
    med = float(np.median(sm))
    mad = 1.4826 * float(np.median(np.abs(sm - med))) + 1e-12
    hi = float(np.percentile(sm, 99.5)) - med
    thr = med + max(3.2 * mad, 0.12 * max(hi, 0.0), 1e-10)
    loc = nd.maximum_filter(sm, size=3, mode='nearest')
    mask = (sm == loc) & (sm > thr)
    mask[0, :] = mask[-1, :] = False
    mask[:, 0] = mask[:, -1] = False
    Y, X = np.mgrid[:n, :n]
    mask &= ((X - cx) ** 2 + (Y - cy) ** 2 <= rad * rad)
    ys, xs = np.where(mask)
    if ys.size == 0:
        return np.empty(0), np.empty(0)
    fx = xs.astype(float)
    fy = ys.astype(float)
    for k in range(ys.size):
        y = int(ys[k]); x = int(xs[k])
        fx[k] += _sub3(sm[y, x - 1], sm[y, x], sm[y, x + 1])
        fy[k] += _sub3(sm[y - 1, x], sm[y, x], sm[y + 1, x])
    return fx, fy


def _match_particles(pA, pB, u, v, c, rad=16.5):
    xA, yA = _peaks(pA, c, c, rad)
    xB, yB = _peaks(pB, c, c, rad)
    nA = xA.size
    nB = xB.size
    if nA == 0 or nB == 0:
        return None

    uA = nd.map_coordinates(u, [yA, xA], order=1, mode='nearest')
    vA = nd.map_coordinates(v, [yA, xA], order=1, mode='nearest')
    uB = nd.map_coordinates(u, [yB, xB], order=1, mode='nearest')
    vB = nd.map_coordinates(v, [yB, xB], order=1, mode='nearest')

    dx = xB[None, :] - xA[:, None]
    dy = yB[None, :] - yA[:, None]
    pu = 0.5 * (uA[:, None] + uB[None, :])
    pv = 0.5 * (vA[:, None] + vB[None, :])
    r2 = (dx - pu) ** 2 + (dy - pv) ** 2

    tol = 1.7
    t2 = tol * tol
    N = nA + nB
    C = np.full((N, N), t2, float)
    C[:nA, :nB] = np.minimum(r2, 1.0e6)
    C[nA:, nB:] = 0.0

    rows, cols = optimize.linear_sum_assignment(C)
    sel_i = []
    sel_j = []
    for i, j in zip(rows, cols):
        if i < nA and j < nB and r2[i, j] < 2.0 * t2:
            sel_i.append(i)
            sel_j.append(j)
    if len(sel_i) == 0:
        return None
    sel_i = np.asarray(sel_i)
    sel_j = np.asarray(sel_j)
    x1 = xA[sel_i]; y1 = yA[sel_i]
    x2 = xB[sel_j]; y2 = yB[sel_j]
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2),
            x2 - x1, y2 - y1)


def _fit_particles(mx, my, du, dv, c):
    dx = mx - c
    dy = my - c
    nloc = int(np.count_nonzero(dx * dx + dy * dy <= 169.0))
    s = float(np.clip(6.0 * np.sqrt(6.0 / max(nloc, 1)), 5.0, 11.0))

    qx = dx / s
    qy = dy / s
    B = np.stack([np.ones_like(qx), qx, qy,
                  qx * qx, qx * qy, qy * qy], axis=1)
    w0 = np.exp(-(dx * dx + dy * dy) / (2.0 * s * s)) + 1e-12
    sw = float(np.sum(w0))
    reg = sw * np.array([1e-10, 1e-3, 1e-3, 3e-2, 3e-2, 3e-2]) + 1e-12

    w = w0.copy()
    pU = np.zeros(6, float)
    pV = np.zeros(6, float)
    for it in range(3):
        H = B.T @ (B * w[:, None])
        H[np.diag_indices_from(H)] += reg
        rhsU = B.T @ (w * du)
        rhsV = B.T @ (w * dv)
        try:
            pU = np.linalg.solve(H, rhsU)
            pV = np.linalg.solve(H, rhsV)
        except np.linalg.LinAlgError:
            pU = np.linalg.lstsq(H, rhsU, rcond=None)[0]
            pV = np.linalg.lstsq(H, rhsV, rcond=None)[0]
        ru = du - B @ pU
        rv = dv - B @ pV
        rm = np.sqrt(ru * ru + rv * rv)
        sc = float(np.clip(1.4826 * np.median(rm), 0.08, 0.50))
        w = w0 / (1.0 + (rm / (3.0 * sc)) ** 2)

    fac = 8.25 / (s * s)
    ue = float(pU[0] + (pU[3] + pU[5]) * fac)
    ve = float(pV[0] + (pV[3] + pV[5]) * fac)

    sw = float(np.sum(w)) + 1e-12
    neff = sw * sw / (float(np.sum(w * w)) + 1e-12)
    ru = du - B @ pU
    rv = dv - B @ pV
    rm = np.sqrt(ru * ru + rv * rv)
    med_res = float(np.median(rm))
    return ue, ve, neff, med_res


def estimate(A, B, G):
    k0, n = 20, 88
    pA = _prep(A, G, k0, n)
    pB = _prep(B, G, k0, n)

    if float(np.std(pA)) + float(np.std(pB)) <= 1e-10:
        return 0.0, 0.0

    u0, v0 = _global_shift(pA, pB)
    dens = _density_estimate(0.5 * (pA + pB))
    sig_fine = float(np.clip(6.6 - 0.28 * dens, 3.2, 6.6))

    midA = nd.gaussian_filter(pA, 0.60, mode='nearest')[::2, ::2]
    midB = nd.gaussian_filter(pB, 0.60, mode='nearest')[::2, ::2]
    nl = midA.shape[0]
    uc = np.full((nl, nl), u0 / 2.0, float)
    vc = np.full((nl, nl), v0 / 2.0, float)

    sig_c = max(1.70, 0.50 * sig_fine)
    uc, vc = _run_level(midA, midB, uc, vc,
                        sig_c, max(0.70, 0.25 * sig_c),
                        5, 1.6, 5.5, order=1)

    u = nd.zoom(uc, 2.0, order=1) * 2.0
    v = nd.zoom(vc, 2.0, order=1) * 2.0
    u, v = _run_level(pA, pB, u, v,
                      sig_fine, max(0.80, 0.24 * sig_fine),
                      4, 0.75, 10.5, order=3)

    c = (n - 1) / 2.0
    dense_u = float(np.mean(u[39:49, 39:49]))
    dense_v = float(np.mean(v[39:49, 39:49]))

    mp = _match_particles(pA, pB, u, v, c, rad=16.5)
    if mp is None:
        return dense_u, dense_v

    ue, ve, neff, med_res = _fit_particles(mp[0], mp[1], mp[2], mp[3], c)

    wp = neff / (neff + 2.0)
    if med_res > 0.30:
        wp *= 1.0 / (1.0 + (med_res / 0.40) ** 2)
    if abs(ue - dense_u) + abs(ve - dense_v) > 3.0:
        wp *= 0.35
    wp = float(np.clip(wp, 0.0, 0.88))

    uf = (1.0 - wp) * dense_u + wp * ue
    vf = (1.0 - wp) * dense_v + wp * ve
    return float(np.clip(uf, -11.0, 11.0)), float(np.clip(vf, -11.0, 11.0))
