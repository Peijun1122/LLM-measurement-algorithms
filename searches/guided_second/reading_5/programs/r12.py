import numpy as np
from scipy import ndimage as nd


def _prep(I, G, k0, n):
    r = (np.asarray(I[k0:k0 + n, k0:k0 + n], float) -
         np.asarray(G[k0:k0 + n, k0:k0 + n], float))
    return (nd.gaussian_filter(r, 0.80, mode='nearest') -
            nd.gaussian_filter(r, 2.50, mode='nearest'))


def _sub3(a, b, c):
    den = a - 2.0 * b + c
    if den >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))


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


def _density(p):
    n = p.shape[0]
    sm = nd.gaussian_filter(p, 1.0, mode='nearest')
    med = float(np.median(sm))
    mad = 1.4826 * float(np.median(np.abs(sm - med))) + 1e-12
    loc = nd.maximum_filter(sm, size=3, mode='nearest')
    m = (sm == loc) & (sm > med + 2.8 * mad)
    m[0, :] = m[-1, :] = False
    m[:, 0] = m[:, -1] = False
    return 100.0 * float(np.count_nonzero(m)) / float(n * n)


def _corr_modes(pA, pB, R=11):
    n = pA.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    c0 = (n - 1) / 2.0
    W = np.exp(-((X - c0) ** 2 + (Y - c0) ** 2) / (2.0 * 21.0 ** 2))

    sw = float(W.sum()) + 1e-12
    muA = float((W * pA).sum() / sw)
    muB = float((W * pB).sum() / sw)
    Au = pA - muA
    Bu = pB - muB
    Aw = Au * W
    Bw = Bu * W

    FAw = np.fft.fft2(Aw)
    FAu = np.fft.fft2(Au)
    FBw = np.fft.fft2(Bw)
    FBu = np.fft.fft2(Bu)

    Cf = np.fft.ifft2(np.conj(FAw) * FBu).real
    Cb = np.fft.ifft2(np.conj(FBw) * FAu).real

    nf = np.sqrt(float((Aw * Aw).sum()) * float((Bu * Bu).sum())) + 1e-12
    nb = np.sqrt(float((Bw * Bw).sum()) * float((Au * Au).sum())) + 1e-12
    Cf /= nf
    Cb /= nb

    # Cb(-u): backward correlation evaluated at the negated displacement.
    Cb_neg = np.roll(Cb[::-1, ::-1], (1, 1), axis=(0, 1))
    C = np.fft.fftshift(0.5 * (Cf + Cb_neg))

    c = n // 2
    S = C[c - R:c + R + 1, c - R:c + R + 1].astype(float)
    base = float(np.median(S))
    mad = 1.4826 * float(np.median(np.abs(S - base))) + 1e-12
    M = S - base

    lm = nd.maximum_filter(M, size=3, mode='nearest')
    ys, xs = np.where(M == lm)
    if ys.size == 0:
        return [(0.0, 0.0, 0.0)]

    vals = M[ys, xs]
    order = np.argsort(-vals)
    vmax = float(vals[order[0]])
    if not np.isfinite(vmax) or vmax <= 0.0:
        return [(0.0, 0.0, 0.0)]

    thr = max(0.22 * vmax, 3.5 * mad, 1e-12)
    chosen = []
    for q in order:
        j = int(ys[q])
        i = int(xs[q])
        val = float(vals[q])
        if val < thr:
            break
        if j <= 0 or j >= M.shape[0] - 1 or i <= 0 or i >= M.shape[1] - 1:
            continue
        if any((j - pj) ** 2 + (i - pi) ** 2 < 30.0
               for (_, pj, pi) in chosen):
            continue
        y = c - R + j
        x = c - R + i
        sy = _sub3(C[y - 1, x], C[y, x], C[y + 1, x])
        sx = _sub3(C[y, x - 1], C[y, x], C[y, x + 1])
        u = float(np.clip(x - c + sx, -10.5, 10.5))
        v = float(np.clip(y - c + sy, -10.5, 10.5))
        chosen.append((val, j, i))
        if len(chosen) >= 2:
            break

    if not chosen:
        j, i = np.unravel_index(int(np.argmax(M)), M.shape)
        if 0 < j < M.shape[0] - 1 and 0 < i < M.shape[1] - 1:
            y = c - R + j
            x = c - R + i
            sy = _sub3(C[y - 1, x], C[y, x], C[y + 1, x])
            sx = _sub3(C[y, x - 1], C[y, x], C[y, x + 1])
            return [(float(x - c + sx), float(y - c + sy), max(float(M[j, i]), 0.0))]
        return [(0.0, 0.0, 0.0)]

    out = []
    for val, j, i in chosen:
        y = c - R + j
        x = c - R + i
        sy = _sub3(C[y - 1, x], C[y, x], C[y + 1, x])
        sx = _sub3(C[y, x - 1], C[y, x], C[y, x + 1])
        u = float(np.clip(x - c + sx, -10.5, 10.5))
        v = float(np.clip(y - c + sy, -10.5, 10.5))
        out.append((u, v, max(float(val), 0.0)))
    return out


def _lk_level(a, b, u, v, sig_t, sig_s, iters,
              clip_step, clip_max, order=1, prefiltered=False):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    u = np.asarray(u, float).copy()
    v = np.asarray(v, float).copy()

    if order == 3:
        if prefiltered:
            af, bf = a, b
        else:
            af = nd.spline_filter(a, order=3, mode='nearest')
            bf = nd.spline_filter(b, order=3, mode='nearest')

    eps = 1e-12
    Aw = np.zeros_like(a, float)
    Bw = np.zeros_like(b, float)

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
        valid = ((xxA > 1.0) & (xxA < n - 2.0) &
                 (yyA > 1.0) & (yyA < n - 2.0) &
                 (xxB > 1.0) & (xxB < n - 2.0) &
                 (yyB > 1.0) & (yyB < n - 2.0))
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
        wr = vf / (1.0 + (r / (3.2 * scale)) ** 2)

        gx2 = nd.gaussian_filter(wr * Ix * Ix, sig_t, mode='nearest')
        gxy = nd.gaussian_filter(wr * Ix * Iy, sig_t, mode='nearest')
        gy2 = nd.gaussian_filter(wr * Iy * Iy, sig_t, mode='nearest')
        bx = -nd.gaussian_filter(wr * Ix * r, sig_t, mode='nearest')
        by = -nd.gaussian_filter(wr * Iy * r, sig_t, mode='nearest')

        tr = gx2 + gy2
        lam = 0.028 * tr + 1e-9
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

        csm = nd.gaussian_filter(conf, sig_s, mode='nearest') + 1e-9
        du = nd.gaussian_filter(conf * du, sig_s, mode='nearest') / csm
        dv = nd.gaussian_filter(conf * dv, sig_s, mode='nearest') / csm

        du = np.clip(du, -clip_step, clip_step)
        dv = np.clip(dv, -clip_step, clip_step)
        u = np.clip(u + du, -clip_max, clip_max)
        v = np.clip(v + dv, -clip_max, clip_max)

        if max(float(np.max(np.abs(du))),
               float(np.max(np.abs(dv)))) < 0.006:
            break

    return u, v, Aw, Bw


def estimate(A, B, G):
    # 88 x 88 crop centred exactly on global (63.5, 63.5).
    k0, n = 20, 88
    pA = _prep(A, G, k0, n)
    pB = _prep(B, G, k0, n)

    if float(np.std(pA)) + float(np.std(pB)) <= 1e-11:
        return 0.0, 0.0

    dens = _density(0.5 * (pA + pB))
    sig_fine = float(np.clip(7.3 - 0.33 * dens, 4.0, 7.3))

    modes = _corr_modes(pA, pB, R=11)
    if not modes:
        return 0.0, 0.0

    midA = _down(pA)
    midB = _down(pB)
    af = nd.spline_filter(pA, order=3, mode='nearest')
    bf = nd.spline_filter(pB, order=3, mode='nearest')

    sig_m = max(2.55, 0.39 * sig_fine)
    sig_ms = max(0.70, 0.28 * sig_m)

    fields = []
    warped = []
    amps = []

    for (su, sv, amp) in modes:
        nl = midA.shape[0]
        uc = np.full((nl, nl), su * 0.5, float)
        vc = np.full((nl, nl), sv * 0.5, float)

        uc, vc, _, _ = _lk_level(
            midA, midB, uc, vc,
            sig_t=sig_m, sig_s=sig_ms,
            iters=4, clip_step=2.0, clip_max=6.0,
            order=1, prefiltered=False
        )

        uf0 = _up(uc)
        vf0 = _up(vc)
        sig_s = max(0.92, 0.28 * sig_fine)

        uf, vf, Aw, Bw = _lk_level(
            af, bf, uf0, vf0,
            sig_t=sig_fine, sig_s=sig_s,
            iters=3, clip_step=0.80, clip_max=11.0,
            order=3, prefiltered=True
        )

        fields.append((uf, vf))
        warped.append((Aw, Bw))
        amps.append(amp)

    if len(fields) == 1:
        uf, vf = fields[0]
        return (float(np.clip(np.mean(uf[39:49, 39:49]), -11.0, 11.0)),
                float(np.clip(np.mean(vf[39:49, 39:49]), -11.0, 11.0)))

    # Local symmetric alignment score for each motion branch.
    madA = 1.4826 * float(np.median(np.abs(pA - np.median(pA)))) + 1e-12
    madB = 1.4826 * float(np.median(np.abs(pB - np.median(pB)))) + 1e-12
    scl = max(3.0 * 0.5 * (madA + madB), 1e-9)
    sig_score = float(np.clip(0.62 * sig_fine, 2.8, 4.8))

    scores = []
    for (Aw, Bw) in warped:
        qa = np.tanh(Aw / scl)
        qb = np.tanh(Bw / scl)
        ab = nd.gaussian_filter(qa * qb, sig_score, mode='nearest')
        aa = nd.gaussian_filter(qa * qa, sig_score, mode='nearest')
        bb = nd.gaussian_filter(qb * qb, sig_score, mode='nearest')
        sc = 2.0 * ab / (aa + bb + 1e-9)
        scores.append(sc)

    amax = max(amps) + 1e-12
    tau = 0.115
    log0 = scores[0] / tau + 0.30 * (amps[0] / amax)
    log1 = scores[1] / tau + 0.30 * (amps[1] / amax)
    mx = np.maximum(log0, log1)
    e0 = np.exp(np.clip(log0 - mx, -40.0, 0.0))
    e1 = np.exp(np.clip(log1 - mx, -40.0, 0.0))
    p0 = e0 / (e0 + e1 + 1e-12)

    u0, v0 = fields[0]
    u1, v1 = fields[1]
    ub = p0 * u0 + (1.0 - p0) * u1
    vb = p0 * v0 + (1.0 - p0) * v1

    return (float(np.clip(np.mean(ub[39:49, 39:49]), -11.0, 11.0)),
            float(np.clip(np.mean(vb[39:49, 39:49]), -11.0, 11.0)))
