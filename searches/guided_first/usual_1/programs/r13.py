import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    D = np.asarray(I, float) - np.asarray(G, float)
    P = nd.gaussian_filter(D, 0.55) - nd.gaussian_filter(D, 3.20)
    return P - float(np.median(P))


def _hann_window(n, size):
    h = np.hanning(size)
    w = np.zeros((n, n), float)
    k = (n - size) // 2
    w[k:k + size, k:k + size] = np.outer(h, h)
    return w


def _window_variance(size):
    h = np.hanning(size)
    xs = np.arange(size, dtype=float) - (size - 1) / 2.0
    return float((h * xs * xs).sum() / max(h.sum(), 1e-20))


def _corr_surface(PA, PB, w, FPB, FPB2):
    n = PA.shape[0]
    sw = float(w.sum()) + 1e-20
    wa = w * PA
    sa = float(wa.sum())
    sa2 = float((wa * PA).sum()) - sa * sa / sw
    fwa = np.fft.fft2(wa)
    fw = np.fft.fft2(w)

    sab = np.fft.ifft2(np.conj(fwa) * FPB).real
    sb = np.fft.ifft2(np.conj(fw) * FPB).real
    sb2 = np.fft.ifft2(np.conj(fw) * FPB2).real

    num = sab - sa * sb / sw
    va = max(sa2, 1e-12 * max(float((wa * PA).sum()), 1.0))
    vb = np.maximum(sb2 - sb * sb / sw,
                    1e-12 * np.maximum(sb2, 1.0))
    C = num / np.sqrt(va * vb)
    return np.fft.fftshift(C)


def _peak(C, guess, rad, lim=10):
    n = C.shape[0]
    c = n // 2
    gx, gy = guess
    xlo = max(-lim, int(np.floor(gx)) - rad)
    xhi = min(lim, int(np.ceil(gx)) + rad)
    ylo = max(-lim, int(np.floor(gy)) - rad)
    yhi = min(lim, int(np.ceil(gy)) + rad)
    if xlo > xhi or ylo > yhi:
        return 0.0, 0.0, -1.0, 0.0

    sub = C[c + ylo:c + yhi + 1, c + xlo:c + xhi + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    u = float(xlo + ii)
    v = float(ylo + jj)
    cp = float(sub[jj, ii])

    sq = C[c - lim:c + lim + 1, c - lim:c + lim + 1]
    med = float(np.median(sq))
    mad = 1.4826 * float(np.median(np.abs(sq - med))) + 1e-6
    z = (cp - med) / mad
    if not np.isfinite(z):
        z = 0.0
    return u, v, cp, float(z)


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
    return (float(np.clip(sol[0], -1.15 * h, 1.15 * h)),
            float(np.clip(sol[1], -1.15 * h, 1.15 * h)), True)


def _refine_scale(PA, PBsp, n, S, u0, v0):
    k = (n - S) // 2
    a = PA[k:k + S, k:k + S]
    h1 = np.hanning(S)
    w = np.outer(h1, h1)
    yy, xx = np.mgrid[k:k + S, k:k + S].astype(float)
    sw = float(w.sum()) + 1e-20
    ac = a - float((w * a).sum() / sw)
    va = float((w * ac * ac).sum())
    if va <= 1e-18:
        return float(u0), float(v0)

    def corr_at(dx, dy):
        b = nd.map_coordinates(PBsp, [yy + dy, xx + dx], order=3,
                               mode='nearest', prefilter=False)
        bc = b - float((w * b).sum() / sw)
        vb = float((w * bc * bc).sum())
        if vb <= 1e-18:
            return -2.0
        return float((w * ac * bc).sum() / np.sqrt(va * vb))

    u = float(u0)
    v = float(v0)
    for h in (0.50, 0.25):
        cur = corr_at(u, v)
        offs = (-h, 0.0, h)
        vals = np.empty((3, 3), float)
        for iy, oy in enumerate(offs):
            for ix, ox in enumerate(offs):
                if ix == 1 and iy == 1:
                    vals[iy, ix] = cur
                else:
                    vals[iy, ix] = corr_at(u + ox, v + oy)
        du, dv, ok = _qvertex(vals, h)
        if ok:
            un = float(np.clip(u + du, -9.8, 9.8))
            vn = float(np.clip(v + dv, -9.8, 9.8))
            if corr_at(un, vn) > cur + 1e-8:
                u, v = un, vn
    return float(np.clip(u, -9.8, 9.8)), float(np.clip(v, -9.8, 9.8))


def _score_shift(PA, PBsp, S, dx, dy):
    n = PA.shape[0]
    k = (n - S) // 2
    a = PA[k:k + S, k:k + S]
    h1 = np.hanning(S)
    w = np.outer(h1, h1)
    yy, xx = np.mgrid[k:k + S, k:k + S].astype(float)
    sw = float(w.sum()) + 1e-20
    ac = a - float((w * a).sum() / sw)
    va = float((w * ac * ac).sum())
    if va <= 1e-18:
        return -2.0
    b = nd.map_coordinates(PBsp, [yy + dy, xx + dx], order=3,
                           mode='nearest', prefilter=False)
    bc = b - float((w * b).sum() / sw)
    vb = float((w * bc * bc).sum())
    if vb <= 1e-18:
        return -2.0
    return float((w * ac * bc).sum() / np.sqrt(va * vb))


def _peak_positions(P, threshold=1.2, ymin=5, ymax=123):
    mx = nd.maximum_filter(P, size=3, mode='nearest')
    mask = (P == mx) & (P > threshold)
    mask[:ymin, :] = False
    mask[ymax:, :] = False
    mask[:, :ymin] = False
    mask[:, ymax:] = False
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0), ys, xs

    val = P[ys, xs]
    left = P[ys, xs - 1]
    right = P[ys, xs + 1]
    down = P[ys - 1, xs]
    up = P[ys + 1, xs]

    denx = left - 2.0 * val + right
    deny = down - 2.0 * val + up
    dx = np.zeros(len(val), float)
    dy = np.zeros(len(val), float)
    ox = denx < -1e-12
    oy = deny < -1e-12
    dx[ox] = np.clip(0.5 * (left[ox] - right[ox]) / denx[ox], -0.5, 0.5)
    dy[oy] = np.clip(0.5 * (down[oy] - up[oy]) / deny[oy], -0.5, 0.5)
    return xs + dx, ys + dy, val, ys, xs


def _descriptors(P, ys, xs, half=3):
    win = 2 * half + 1
    sw = np.lib.stride_tricks.sliding_window_view(P, (win, win))
    D = sw[ys - half, xs - half].reshape(len(ys), win * win).copy()
    D = D - D.mean(axis=1, keepdims=True)
    nrm = np.sqrt((D * D).sum(axis=1))
    good = nrm > 1e-6
    D[good] /= nrm[good, None]
    return D, nrm


def _match_particles(aidx, predx, predy, ax, ay, adesc,
                     bx, by, bdesc, R):
    used_a = set()
    used_b = set()
    pairs = []
    for ai in aidx:
        ddx = bx - predx[ai]
        ddy = by - predy[ai]
        d2 = ddx * ddx + ddy * ddy
        cand = np.nonzero(d2 < R * R)[0]
        if len(cand) == 0:
            continue
        corr = bdesc[cand] @ adesc[ai]
        ok = corr > 0.10
        if not np.any(ok):
            continue
        cand = cand[ok]
        corr = corr[ok]
        dd = d2[cand]
        score = corr - 0.012 * dd
        order = np.argsort(score)[::-1][:8]
        for q in order:
            bi = int(cand[q])
            pairs.append((float(score[q]), int(ai), bi, float(corr[q])))

    if len(pairs) == 0:
        return [], [], []
    pairs.sort(key=lambda z: z[0], reverse=True)
    ai_out, bi_out, q_out = [], [], []
    for sc, ai, bi, cr in pairs:
        if ai in used_a or bi in used_b:
            continue
        used_a.add(ai)
        used_b.add(bi)
        ai_out.append(ai)
        bi_out.append(bi)
        q_out.append(cr)
    return ai_out, bi_out, q_out


def _fit_flow(xa, ya, du, dv, qual, c, degree=1, sigma=18.0):
    n = len(xa)
    if n < (4 if degree == 1 else 7):
        return None
    tx = (xa - c) / 15.0
    ty = (ya - c) / 15.0
    if degree == 1:
        X = np.column_stack([np.ones(n), tx, ty])
    else:
        X = np.column_stack([np.ones(n), tx, ty,
                             tx * tx, tx * ty, ty * ty])
    Y = np.column_stack([du, dv])
    rr = (xa - c) ** 2 + (ya - c) ** 2
    cr = np.clip(qual, 0.05, 1.0)
    base_w = cr * cr * np.exp(-rr / (2.0 * sigma * sigma)) + 1e-6
    ww = base_w.copy()
    C = np.zeros((X.shape[1], 2), float)
    for _ in range(4):
        sw = float(ww.sum()) + 1e-12
        H = (X * ww[:, None]).T @ X
        if degree == 1:
            pen = np.array([0.0, 0.01, 0.01]) * sw
        else:
            pen = np.array([0.0, 0.01, 0.01, 0.15, 0.15, 0.15]) * sw
        H = H + np.diag(pen + 1e-10)
        RHS = X.T @ (ww[:, None] * Y)
        try:
            C = np.linalg.solve(H, RHS)
        except np.linalg.LinAlgError:
            return None
        res = np.hypot(Y[:, 0] - X @ C[:, 0], Y[:, 1] - X @ C[:, 1])
        scale = 1.4826 * float(np.median(res)) + 0.02
        scale = float(np.clip(scale, 0.03, 0.8))
        ww = base_w / (1.0 + (res / (2.5 * scale)) ** 2)
    res = np.hypot(Y[:, 0] - X @ C[:, 0], Y[:, 1] - X @ C[:, 1])
    med = float(np.median(res))
    inl = float(np.mean(res < 0.40))
    return C, med, inl


def _multiscale_base(PA, PB, PBsp, particle_counts):
    n = PA.shape[0]
    FPB = np.fft.fft2(PB)
    FPB2 = np.fft.fft2(PB * PB)

    scales = (46, 32, 22)
    recs = []
    guess = (0.0, 0.0)
    radii = (10, 5, 4)
    for S, rad in zip(scales, radii):
        w = _hann_window(n, S)
        C = _corr_surface(PA, PB, w, FPB, FPB2)
        u0, v0, cp, z = _peak(C, guess, rad=rad, lim=10)
        if z > 1.7:
            u, v = _refine_scale(PA, PBsp, n, S, u0, v0)
        else:
            u, v = float(u0), float(v0)
        recs.append({'S': S, 'var': _window_variance(S),
                     'u': u, 'v': v, 'cp': cp, 'z': z})
        if z > 2.2:
            guess = (u0, v0)

    wide, mid, small = recs[0], recs[1], recs[2]

    # Central Hann-16 has variance almost exactly equal to the mean square
    # offset of the requested central 10x10 block.
    target_var = 8.25

    good_w = np.isfinite(wide['u']) and wide['z'] > 1.8 and wide['cp'] > 0.005
    good_m = np.isfinite(mid['u']) and mid['z'] > 2.8 and mid['cp'] > 0.018
    good_s = (np.isfinite(small['u']) and small['z'] > 4.2
              and small['cp'] > 0.035 and particle_counts >= 2)

    def dist(a, b):
        return float(np.hypot(a['u'] - b['u'], a['v'] - b['v']))

    u_ans, v_ans = wide['u'], wide['v']
    if not good_w:
        if good_m:
            u_ans, v_ans = mid['u'], mid['v']
        elif good_s:
            u_ans, v_ans = small['u'], small['v']

    if good_m and good_w:
        if mid['z'] + 1.5 * mid['cp'] > wide['z'] + 1.5 * wide['cp'] or dist(mid, wide) < 1.0:
            u_ans, v_ans = mid['u'], mid['v']
        if dist(mid, wide) > 3.2:
            # Pick the more significant of two inconsistent rigid peaks.
            if wide['z'] > mid['z']:
                u_ans, v_ans = wide['u'], wide['v']
            else:
                u_ans, v_ans = mid['u'], mid['v']

    if good_s:
        if good_m and dist(small, mid) < 2.5:
            dv0 = small['var'] - mid['var']
            su = (small['u'] - mid['u']) / dv0
            sv = (small['v'] - mid['v']) / dv0
            cu = 0.78 * su * (target_var - small['var'])
            cv = 0.78 * sv * (target_var - small['var'])
            mag = float(np.hypot(cu, cv))
            if mag > 0.85:
                cu *= 0.85 / mag
                cv *= 0.85 / mag
            u_ans = small['u'] + cu
            v_ans = small['v'] + cv

            if (good_w and dist(small, mid) < 1.8
                    and dist(mid, wide) < 2.0):
                vs = np.array([small['var'], mid['var'], wide['var']])
                us = np.array([small['u'], mid['u'], wide['u']])
                vv = np.array([small['v'], mid['v'], wide['v']])
                ww = np.array([small['z'], mid['z'], wide['z']])
                ww = np.clip(ww - 2.0, 0.0, 20.0) ** 2 + 1e-6
                sw = float(ww.sum())
                vm = float((ww * vs).sum() / sw)
                um = float((ww * us).sum() / sw)
                wm = float((ww * vv).sum() / sw)
                den = float((ww * (vs - vm) ** 2).sum()) + 1e-20
                bu = float((ww * (vs - vm) * (us - um)).sum() / den)
                bv = float((ww * (vs - vm) * (vv - wm)).sum() / den)
                pu = small['u'] + 0.90 * bu * (target_var - small['var'])
                pv = small['v'] + 0.90 * bv * (target_var - small['var'])
                if np.hypot(pu - u_ans, pv - v_ans) < 0.6:
                    u_ans, v_ans = pu, pv
        else:
            u_ans, v_ans = small['u'], small['v']
    elif good_m and good_w:
        dv0 = mid['var'] - wide['var']
        su = (mid['u'] - wide['u']) / dv0
        sv = (mid['v'] - wide['v']) / dv0
        cu = 0.38 * su * (target_var - mid['var'])
        cv = 0.38 * sv * (target_var - mid['var'])
        mag = float(np.hypot(cu, cv))
        if mag > 0.9:
            cu *= 0.9 / mag
            cv *= 0.9 / mag
        u_ans = mid['u'] + cu
        v_ans = mid['v'] + cv

    if not (np.isfinite(u_ans) and np.isfinite(v_ans)):
        u_ans, v_ans = 0.0, 0.0
    return (float(np.clip(u_ans, -9.8, 9.8)),
            float(np.clip(v_ans, -9.8, 9.8)))


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]
    c = (n - 1) / 2.0

    PA = _prep(A, G)
    PB = _prep(B, G)

    ma = float(np.median(PA))
    sa = 1.4826 * float(np.median(np.abs(PA - ma))) + 1e-9
    mb = float(np.median(PB))
    sb = 1.4826 * float(np.median(np.abs(PB - mb))) + 1e-9
    PA_n = (PA - ma) / sa
    PB_n = (PB - mb) / sb

    # Count bright-source peaks in the small near-centre aperture.
    mx0 = nd.maximum_filter(PA_n, size=3, mode='nearest')
    pm = (PA_n == mx0) & (PA_n > 1.25)
    kc = 11
    xc = int(round(c))
    particle_counts = int(pm[xc - kc:xc + kc + 1, xc - kc:xc + kc + 1].sum())

    PBsp = nd.spline_filter(PB, order=3, mode='nearest')
    u_base, v_base = _multiscale_base(PA, PB, PBsp, particle_counts)

    # ---- Particle detection and mutual matching ----
    ax, ay, _, ays, axs = _peak_positions(PA_n, threshold=1.2)
    bx, by, _, bys, bxs = _peak_positions(PB_n, threshold=1.2)

    if len(ax) < 3 or len(bx) < 3:
        if not (np.isfinite(u_base) and np.isfinite(v_base)):
            return 0.0, 0.0
        return u_base, v_base

    ra2 = (ax - c) ** 2 + (ay - c) ** 2
    rb2 = (bx - c) ** 2 + (by - c) ** 2
    keep_a = ra2 < 31.0 ** 2
    keep_b = rb2 < 43.0 ** 2
    ax, ay, ays, axs, ra2 = ax[keep_a], ay[keep_a], ays[keep_a], axs[keep_a], ra2[keep_a]
    bx, by, bys, bxs, rb2 = bx[keep_b], by[keep_b], bys[keep_b], bxs[keep_b], rb2[keep_b]

    if len(ax) < 3 or len(bx) < 3:
        return u_base, v_base

    adesc, anrm = _descriptors(PA_n, ays, axs)
    bdesc, bnrm = _descriptors(PB_n, bys, bxs)
    oka = anrm > 1e-5
    okb = bnrm > 1e-5
    ax, ay, ra2, adesc = ax[oka], ay[oka], ra2[oka], adesc[oka]
    bx, by, bdesc = bx[okb], by[okb], bdesc[okb]
    if len(ax) < 3 or len(bx) < 3:
        return u_base, v_base

    if len(ax) > 90:
        score = np.sqrt((adesc * adesc).sum(axis=1)) * 0.0 + 1.0
        score = np.exp(-ra2 / (2.0 * 20.0 * 20.0))
        order = np.argsort(score)[::-1][:90]
        ax, ay, ra2, adesc = ax[order], ay[order], ra2[order], adesc[order]
    if len(bx) > 500:
        scoreb = np.exp(-rb2[okb] / (2.0 * 34.0 * 34.0))
        order = np.argsort(scoreb)[::-1][:500]
        bx, by, bdesc = bx[order], by[order], bdesc[order]

    # First pass: near the centre, predicted by the multiscale estimate.
    inner_ids = np.nonzero(ra2 <= 22.0 ** 2)[0]
    predx = ax + u_base
    predy = ay + v_base
    a1, b1, q1 = _match_particles(inner_ids, predx, predy, ax, ay, adesc,
                                  bx, by, bdesc, 6.5)
    have_stage1 = len(a1) >= 4
    if have_stage1:
        du1 = bx[b1] - ax[a1]
        dv1 = by[b1] - ay[a1]
        f1 = _fit_flow(ax[a1], ay[a1], du1, dv1, np.asarray(q1),
                       c, degree=1, sigma=20.0)
        if f1 is not None:
            C1 = f1[0]
            tx_all = (ax - c) / 15.0
            ty_all = (ay - c) / 15.0
            pu = C1[0, 0] + C1[1, 0] * tx_all + C1[2, 0] * ty_all
            pv = C1[0, 1] + C1[1, 1] * tx_all + C1[2, 1] * ty_all
            predx = ax + pu
            predy = ay + pv
            R2 = 3.6
        else:
            have_stage1 = False
            R2 = 7.5
    else:
        R2 = 7.5

    # Second pass over a wider particle neighbourhood.
    all_ids = np.arange(len(ax))
    a2, b2, q2 = _match_particles(all_ids, predx, predy, ax, ay, adesc,
                                  bx, by, bdesc, R2)
    if len(a2) >= 4:
        ai_use, bi_use, q_use = a2, b2, q2
    elif have_stage1:
        ai_use, bi_use, q_use = a1, b1, q1
    else:
        if not (np.isfinite(u_base) and np.isfinite(v_base)):
            return 0.0, 0.0
        return u_base, v_base

    xa = ax[ai_use]
    ya = ay[ai_use]
    du = bx[bi_use] - xa
    dv = by[bi_use] - ya
    qual = np.asarray(q_use, float)
    nmatch = len(xa)

    degree = 2 if nmatch >= 7 else 1
    fit = _fit_flow(xa, ya, du, dv, qual, c,
                    degree=degree, sigma=(18.0 if degree == 2 else 12.0))
    if fit is None:
        return u_base, v_base

    C, med_res, inlier_frac = fit
    up = float(C[0, 0])
    vp = float(C[0, 1])
    if degree == 2:
        up += (8.25 / 225.0) * float(C[3, 0] + C[5, 0])
        vp += (8.25 / 225.0) * float(C[3, 1] + C[5, 1])

    if not (np.isfinite(up) and np.isfinite(vp)):
        return u_base, v_base
    up = float(np.clip(up, -9.8, 9.8))
    vp = float(np.clip(vp, -9.8, 9.8))

    # Validate with Hann-16, whose spatial variance matches the central 10x10.
    sc_base = _score_shift(PA, PBsp, 16, u_base, v_base)
    sc_pt = _score_shift(PA, PBsp, 16, up, vp)

    r_in = np.hypot(xa - c, ya - c)
    n_inner = int(np.sum(r_in <= 16.0))
    strong = (nmatch >= 7 and med_res < 0.28 and n_inner >= 2
              and inlier_frac > 0.58)
    valid = (nmatch >= 4 and med_res < 0.46 and inlier_frac > 0.48)

    use_u, use_v = u_base, v_base
    if valid:
        if sc_pt > sc_base + 0.003:
            use_u, use_v = up, vp
        elif strong and sc_pt > sc_base - 0.008:
            use_u = 0.55 * up + 0.45 * u_base
            use_v = 0.55 * vp + 0.45 * v_base
        elif nmatch >= 6 and sc_pt > sc_base + 0.000:
            use_u = 0.65 * up + 0.35 * u_base
            use_v = 0.65 * vp + 0.35 * v_base

    if not (np.isfinite(use_u) and np.isfinite(use_v)):
        return 0.0, 0.0
    return (float(np.clip(use_u, -9.8, 9.8)),
            float(np.clip(use_v, -9.8, 9.8)))
