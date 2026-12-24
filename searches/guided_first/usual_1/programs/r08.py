import numpy as np
from scipy import ndimage as nd


def _make_window(n, size):
    w = np.zeros((n, n), float)
    h = np.hanning(size)
    k = (n - size) // 2
    w[k:k + size, k:k + size] = np.outer(h, h)
    return w


def _subpix(C, j, i):
    n0, n1 = C.shape
    dx = dy = 0.0
    if 0 < i < n1 - 1:
        l, c, r = C[j, i - 1], C[j, i], C[j, i + 1]
        d = l - 2.0 * c + r
        if d < -1e-12:
            dx = float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
    if 0 < j < n0 - 1:
        u, c, d = C[j - 1, i], C[j, i], C[j + 1, i]
        q = u - 2.0 * c + d
        if q < -1e-12:
            dy = float(np.clip(0.5 * (u - d) / q, -0.5, 0.5))
    return dx, dy


def _global_estimate(PA, PB):
    n = PA.shape[0]
    w = _make_window(n, 48)
    sw = float(w.sum()) + 1e-12
    wa = w * PA
    sa = float(wa.sum())
    sa2 = float((wa * PA).sum()) - sa * sa / sw

    fwa = np.fft.fft2(wa)
    fw = np.fft.fft2(w)
    fpb = np.fft.fft2(PB)
    fpb2 = np.fft.fft2(PB * PB)

    sab = np.fft.ifft2(np.conj(fwa) * fpb).real
    sb = np.fft.ifft2(np.conj(fw) * fpb).real
    sb2 = np.fft.ifft2(np.conj(fw) * fpb2).real

    num = sab - sa * sb / sw
    va = max(sa2, 1e-9)
    vb = np.maximum(sb2 - sb * sb / sw, 1e-9)
    C = np.fft.fftshift(num / np.sqrt(va * vb))

    cc = n // 2
    R = 10
    S = C[cc - R:cc + R + 1, cc - R:cc + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    dx, dy = _subpix(S, jj, ii)
    u = (ii - R) + dx
    v = (jj - R) + dy
    cp = float(S[jj, ii])
    if not np.isfinite(u) or not np.isfinite(v):
        return 0.0, 0.0, -1.0
    return float(u), float(v), cp


def _batch_corr(PA, PBimg, offsets, P, R, NFFT):
    n = PA.shape[0]
    half = n // 2
    M = len(offsets)
    Q = P + 2 * R
    L = 2 * R + 1

    Ap = np.empty((M, P, P), float)
    Bp = np.empty((M, Q, Q), float)
    for m, (ox, oy) in enumerate(offsets):
        ay = half - P // 2 + oy
        ax = half - P // 2 + ox
        by = half - Q // 2 + oy
        bx = half - Q // 2 + ox
        Ap[m] = PA[ay:ay + P, ax:ax + P]
        Bp[m] = PBimg[by:by + Q, bx:bx + Q]

    Ap = Ap - Ap.mean(axis=(-2, -1), keepdims=True)
    va = (Ap * Ap).sum(axis=(-2, -1))
    ar = Ap[:, ::-1, ::-1]

    FA = np.fft.rfft2(ar, s=(NFFT, NFFT), axes=(-2, -1))
    FB = np.fft.rfft2(Bp, s=(NFFT, NFFT), axes=(-2, -1))
    conv = np.fft.irfft2(FB * FA, s=(NFFT, NFFT), axes=(-2, -1))
    s0 = P - 1
    raw = conv[:, s0:s0 + L, s0:s0 + L]

    S1 = np.zeros((M, Q + 1, Q + 1), float)
    S2 = np.zeros((M, Q + 1, Q + 1), float)
    S1[:, 1:, 1:] = np.cumsum(np.cumsum(Bp, axis=1), axis=2)
    S2[:, 1:, 1:] = np.cumsum(np.cumsum(Bp * Bp, axis=1), axis=2)

    i0 = np.arange(L)
    i1 = i0 + P
    b1 = (S1[:, i1[:, None], i1[None, :]]
          - S1[:, i0[:, None], i1[None, :]]
          - S1[:, i1[:, None], i0[None, :]]
          + S1[:, i0[:, None], i0[None, :]])
    b2 = (S2[:, i1[:, None], i1[None, :]]
          - S2[:, i0[:, None], i1[None, :]]
          - S2[:, i1[:, None], i0[None, :]]
          + S2[:, i0[:, None], i0[None, :]])

    varb = b2 - b1 * b1 / float(P * P)
    den = np.sqrt(np.maximum(va[:, None, None], 1e-12)
                  * np.maximum(varb, 1e-12))
    C = np.clip(raw / den, -2.0, 2.0)

    us = np.zeros(M, float)
    vs = np.zeros(M, float)
    ws = np.zeros(M, float)

    for m in range(M):
        if va[m] < 1e-8:
            continue
        c = C[m]
        jj, ii = np.unravel_index(np.argmax(c), c.shape)
        if jj == 0 or ii == 0 or jj == L - 1 or ii == L - 1:
            continue
        cp = float(c[jj, ii])
        if cp <= 0.04:
            continue
        mu = float(c.mean())
        sd = float(c.std()) + 1e-9
        z = (cp - mu) / sd
        zmin = 1.30 if L >= 15 else (1.50 if L >= 9 else 1.80)
        if z < zmin:
            continue
        dx, dy = _subpix(c, jj, ii)
        us[m] = (ii - R) + dx
        vs[m] = (jj - R) + dy
        ws[m] = max(cp, 0.02) ** 2 * max(z - 0.8, 0.05)

    return us, vs, ws


def _regrid(srcx, srcy, su, sv, sw, tx, ty, sigma):
    srcx = np.asarray(srcx, float)
    srcy = np.asarray(srcy, float)
    su = np.asarray(su, float)
    sv = np.asarray(sv, float)
    sw = np.asarray(sw, float)
    tx = np.asarray(tx, float)
    ty = np.asarray(ty, float)

    valid = sw > 0
    if np.sum(valid) == 0:
        return np.zeros_like(tx), np.zeros_like(ty)

    vx = srcx[valid]
    vy = srcy[valid]
    vu = su[valid]
    vv = sv[valid]
    w0 = np.clip(sw[valid], 0.0, None)
    med = float(np.median(w0)) + 1e-12
    wb = np.clip(w0 / med, 0.0, 6.0)

    outu = np.zeros(len(tx), float)
    outv = np.zeros(len(ty), float)
    sig2 = 2.0 * sigma * sigma
    SCALE = 10.0

    for k in range(len(tx)):
        ddx = vx - tx[k]
        ddy = vy - ty[k]
        kern = wb * np.exp(-(ddx * ddx + ddy * ddy) / sig2)
        if float(kern.sum()) < 1e-9:
            idx = int(np.argmin(ddx * ddx + ddy * ddy))
            kern = np.zeros_like(kern)
            kern[idx] = 1.0

        ww = kern.copy()
        Xd = np.column_stack([np.ones(len(vx)), ddx / SCALE, ddy / SCALE])
        cu = np.zeros(3, float)
        cv = np.zeros(3, float)
        ok = False

        for _ in range(3):
            sww = float(ww.sum()) + 1e-12
            H = Xd.T @ (Xd * ww[:, None])
            H += np.diag([1e-7, 2e-4, 2e-4]) * sww + 1e-12 * np.eye(3)
            try:
                cu = np.linalg.solve(H, Xd.T @ (ww * vu))
                cv = np.linalg.solve(H, Xd.T @ (ww * vv))
                ok = True
            except np.linalg.LinAlgError:
                ok = False
                break
            ru = vu - Xd @ cu
            rv = vv - Xd @ cv
            res = np.hypot(ru, rv)
            sc = 1.4826 * float(np.median(res)) + 0.10
            sc = float(np.clip(sc, 0.10, 2.5))
            ww = kern / (1.0 + (res / (2.5 * sc)) ** 2)

        if ok and np.all(np.isfinite(cu)) and np.all(np.isfinite(cv)):
            outu[k] = cu[0]
            outv[k] = cv[0]
        else:
            sww = float(kern.sum()) + 1e-12
            outu[k] = float((kern * vu).sum() / sww)
            outv[k] = float((kern * vv).sum() / sww)

    return outu, outv


def _sample_coarse(grid, off0, spacing, ox, oy):
    gx = (np.asarray(ox, float) - off0) / spacing
    gy = (np.asarray(oy, float) - off0) / spacing
    return nd.map_coordinates(grid, [gy, gx], order=1, mode='nearest')


def _full_field(grid, off0, spacing, n):
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)
    gx = (X - c - off0) / spacing
    gy = (Y - c - off0) / spacing
    U = nd.map_coordinates(grid, [gy, gx], order=1, mode='nearest')
    V = nd.map_coordinates(grid, [gy, gx], order=1, mode='nearest')
    # map_coordinates above was applied to grid only; recompute separately is enough
    return U, V, X, Y


def _qvertex(vals, h):
    offs = (-h, 0.0, h)
    oy, ox = np.meshgrid(offs, offs, indexing='ij')
    x = ox.ravel()
    y = oy.ravel()
    z = vals.ravel()
    M = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    try:
        coef, *_ = np.linalg.lstsq(M, z, rcond=None)
    except np.linalg.LinAlgError:
        return 0.0, 0.0, False
    _, cx, cy, cxx, cxy, cyy = coef
    H = np.array([[2.0 * cxx, cxy], [cxy, 2.0 * cyy]], float)
    det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
    if det <= 1e-12 or H[0, 0] >= 0.0 or H[1, 1] >= 0.0:
        return 0.0, 0.0, False
    try:
        sol = np.linalg.solve(H, np.array([-cx, -cy]))
    except np.linalg.LinAlgError:
        return 0.0, 0.0, False
    du = float(np.clip(sol[0], -1.15 * h, 1.15 * h))
    dv = float(np.clip(sol[1], -1.15 * h, 1.15 * h))
    return du, dv, True


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]
    c = (n - 1) / 2.0

    def prep(I):
        D = I - G
        P = nd.gaussian_filter(D, 0.72) - nd.gaussian_filter(D, 3.0)
        med = float(np.median(P))
        sc = 1.4826 * float(np.median(np.abs(P - med))) + 1e-9
        P = (P - med) / sc
        return P

    PA = prep(A)
    PB = prep(B)
    u_glob, v_glob, _ = _global_estimate(PA, PB)

    PBsp = nd.spline_filter(PB, order=3, mode='nearest')

    off5 = [-24.0, -12.0, 0.0, 12.0, 24.0]
    nodes5 = [(x, y) for y in off5 for x in off5]
    sx5 = np.array([p[0] for p in nodes5], float)
    sy5 = np.array([p[1] for p in nodes5], float)

    # Pass 1: absolute local correlations, wide search.
    us1, vs1, ws1 = _batch_corr(PA, PB, nodes5, 28, 10, 80)
    if int(np.sum(ws1 > 0)) < 6:
        return float(np.clip(u_glob, -10.0, 10.0)), float(np.clip(v_glob, -10.0, 10.0))

    u5, v5 = _regrid(sx5, sy5, us1, vs1, ws1, sx5, sy5, 14.0)
    U5 = u5.reshape(5, 5)

    # Warp B by the first smooth field.
    Uf, Vf, Yfull, Xfull = _full_field(U5, -24.0, 12.0, n)
    Bw1 = nd.map_coordinates(PBsp, [Yfull + Vf, Xfull + Uf],
                             order=3, mode='nearest', prefilter=False)

    off7 = [-21.0, -14.0, -7.0, 0.0, 7.0, 14.0, 21.0]
    nodes7 = [(x, y) for y in off7 for x in off7]
    sx7 = np.array([p[0] for p in nodes7], float)
    sy7 = np.array([p[1] for p in nodes7], float)

    # Pass 2: residual correlations after deformation.
    us2, vs2, ws2 = _batch_corr(PA, Bw1, nodes7, 24, 4, 64)
    old_u7, old_v7 = _sample_coarse(U5, -24.0, 12.0, sx7, sy7)
    old_u7 = np.asarray(old_u7)
    old_v7 = np.asarray(old_v7)

    med2 = float(np.median(ws2[ws2 > 0])) if np.any(ws2 > 0) else 1.0
    u_comb = old_u7.copy()
    v_comb = old_v7.copy()
    w_comb = np.full(len(nodes7), 0.12 * med2, float)
    good2 = ws2 > 0
    u_comb[good2] = old_u7[good2] + us2[good2]
    v_comb[good2] = old_v7[good2] + vs2[good2]
    w_comb[good2] = ws2[good2]

    if int(np.sum(good2)) >= 6:
        u7, v7 = _regrid(sx7, sy7, u_comb, v_comb, w_comb,
                         sx7, sy7, 12.0)
    else:
        u7, v7 = old_u7, old_v7
    U7 = u7.reshape(7, 7)

    # Warp again with the 7x7 field.
    Uf2, Vf2, _, _ = _full_field(U7, -21.0, 7.0, n)
    Bw2 = nd.map_coordinates(PBsp, [Yfull + Vf2, Xfull + Uf2],
                             order=3, mode='nearest', prefilter=False)

    # Pass 3: smaller patches, fine residual.
    us3, vs3, ws3 = _batch_corr(PA, Bw2, nodes7, 22, 2, 48)
    med3 = float(np.median(ws3[ws3 > 0])) if np.any(ws3 > 0) else 1.0
    u_comb3 = U7.ravel().copy()
    v_comb3 = V7_grid = U7.ravel() * 0.0
    # Correct initialisation from U7,V7 separately.
    # Recover v7 grid:
    V7 = v7.reshape(7, 7)
    v_comb3 = V7.ravel().copy()
    w_comb3 = np.full(len(nodes7), 0.10 * med3, float)
    good3 = ws3 > 0
    u_comb3[good3] = u_comb3[good3] + us3[good3]
    v_comb3[good3] = v_comb3[good3] + vs3[good3]
    w_comb3[good3] = ws3[good3]

    if int(np.sum(good3)) >= 6:
        u7f, v7f = _regrid(sx7, sy7, u_comb3, v_comb3, w_comb3,
                           sx7, sy7, 11.0)
    else:
        u7f, v7f = U7.ravel(), V7.ravel()

    U7f = u7f.reshape(7, 7)
    V7f = v7f.reshape(7, 7)

    # Final central, centre-weighted residual on the deformed image.
    S = 24
    k = (n - S) // 2
    Ya, Xa = np.mgrid[k:k + S, k:k + S].astype(float)
    a = PA[k:k + S, k:k + S]
    w = _make_window(n, S)[k:k + S, k:k + S]
    sw = float(w.sum()) + 1e-12
    ac = a - float((w * a).sum() / sw)
    vac = float((w * ac * ac).sum())
    if vac <= 0:
        u_fin, v_fin = u_glob, v_glob
    else:
        gx = (Xa - c + 21.0) / 7.0
        gy = (Ya - c + 21.0) / 7.0
        Ufield = nd.map_coordinates(U7f, [gy, gx], order=1, mode='nearest')
        Vfield = nd.map_coordinates(V7f, [gy, gx], order=1, mode='nearest')

        def corr_at(rx, ry):
            b = nd.map_coordinates(
                PBsp, [Ya + Vfield + ry, Xa + Ufield + rx],
                order=3, mode='nearest', prefilter=False
            )
            bc = b - float((w * b).sum() / sw)
            vb = float((w * bc * bc).sum())
            if vb <= 1e-20:
                return -2.0
            return float((w * ac * bc).sum() / np.sqrt(vac * vb))

        best = -2.0
        bx = by = 0
        for oy in (-2, -1, 0, 1, 2):
            for ox in (-2, -1, 0, 1, 2):
                val = corr_at(ox, oy)
                if val > best:
                    best = val
                    bx, by = ox, oy

        if abs(bx) == 2 or abs(by) == 2:
            for oy in range(-3, 4):
                for ox in range(-3, 4):
                    if max(abs(ox), abs(oy)) != 3:
                        continue
                    val = corr_at(ox, oy)
                    if val > best:
                        best = val
                        bx, by = ox, oy

        rx, ry = float(bx), float(by)
        for h in (0.5, 0.25):
            offs = (-h, 0.0, h)
            vals = np.empty((3, 3), float)
            for iy, oy in enumerate(offs):
                for ix, ox in enumerate(offs):
                    vals[iy, ix] = corr_at(rx + ox, ry + oy)
            du, dv, ok = _qvertex(vals, h)
            if ok:
                nx, ny = rx + du, ry + dv
                if corr_at(nx, ny) > corr_at(rx, ry):
                    rx, ry = nx, ny

        cb = corr_at(0.0, 0.0)
        cf = corr_at(rx, ry)
        if np.isfinite(cf) and cf > cb + 0.0015 and np.hypot(rx, ry) < 3.5:
            resx, resy = rx, ry
        else:
            resx, resy = 0.0, 0.0

        # Mean field over the central 10x10 pixels.
        Y10, X10 = np.mgrid[59:69, 59:69].astype(float)
        gx10 = (X10 - c + 21.0) / 7.0
        gy10 = (Y10 - c + 21.0) / 7.0
        U10 = nd.map_coordinates(U7f, [gy10, gx10], order=1, mode='nearest')
        V10 = nd.map_coordinates(V7f, [gy10, gx10], order=1, mode='nearest')
        u_fin = float(U10.mean()) + resx
        v_fin = float(V10.mean()) + resy

    if (not np.isfinite(u_fin)) or (not np.isfinite(v_fin)):
        u_fin, v_fin = u_glob, v_glob

    return float(np.clip(u_fin, -10.0, 10.0)), float(np.clip(v_fin, -10.0, 10.0))
