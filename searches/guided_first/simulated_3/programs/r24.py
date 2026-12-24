import numpy as np
from scipy import ndimage as nd

_C0 = 63.5
_DIFF_CACHE = {}


def _prep(I, G):
    raw = np.asarray(I, float) - np.asarray(G, float)
    hp = raw - nd.gaussian_filter(raw, 4.0, mode='nearest')
    sm = nd.gaussian_filter(hp, 0.50, mode='nearest')
    neg = sm[sm < 0.0]
    if neg.size > 200:
        sig = -float(np.median(neg)) / 0.67448975
    else:
        med = float(np.median(sm))
        sig = 1.4826 * float(np.median(np.abs(sm - med)))
    sig = max(sig, 1e-6)
    return np.maximum(sm - 0.68 * sig, 0.0), sm, sig


def _subpix(l, m, r):
    if l > 1e-9 and m > 1e-9 and r > 1e-9:
        ll, lm, lr = np.log(l), np.log(m), np.log(r)
        d = ll - 2.0 * lm + lr
        if d < -1e-9:
            return float(np.clip(0.5 * (ll - lr) / d, -0.75, 0.75))
    d = l - 2.0 * m + r
    if d < -1e-12:
        return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))
    return 0.0


def _measure(pa, pb, offsets, W, R, pthr, snrmin, maxres=None):
    n = len(offsets)
    meas = np.zeros((n, n, 2), float)
    rawq = np.zeros((n, n), float)
    win = np.outer(np.hanning(W), np.hanning(W))
    sw = float(np.sum(win)) + 1e-12

    ni, nj, x0s, y0s = [], [], [], []
    for iy, oy in enumerate(offsets):
        cy = _C0 + float(oy)
        y0 = int(round(cy - (W - 1) / 2.0))
        for ix, ox in enumerate(offsets):
            cx = _C0 + float(ox)
            x0 = int(round(cx - (W - 1) / 2.0))
            if x0 < 0 or y0 < 0 or x0 + W > 128 or y0 + W > 128:
                continue
            ni.append(iy)
            nj.append(ix)
            x0s.append(x0)
            y0s.append(y0)
    M = len(ni)
    if M == 0:
        return meas, rawq

    AA = np.empty((M, W, W), float)
    BB = np.empty((M, W, W), float)
    for k in range(M):
        y0 = y0s[k]
        x0 = x0s[k]
        AA[k] = pa[y0:y0 + W, x0:x0 + W]
        BB[k] = pb[y0:y0 + W, x0:x0 + W]

    ma = np.sum(AA * win[None], axis=(1, 2)) / sw
    mb = np.sum(BB * win[None], axis=(1, 2)) / sw
    aa = (AA - ma[:, None, None]) * win[None]
    bb = (BB - mb[:, None, None]) * win[None]
    ea = np.sum(aa * aa, axis=(1, 2))
    eb = np.sum(bb * bb, axis=(1, 2))
    good_e = (ea > 1e-15) & (eb > 1e-15)

    fa = np.fft.fft2(aa, axes=(-2, -1))
    fb = np.fft.fft2(bb, axes=(-2, -1))
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(fa) * fb, axes=(-2, -1)).real,
        axes=(-2, -1)
    )
    C /= (np.sqrt(np.maximum(ea * eb, 0.0))[:, None, None] + 1e-15)

    c = W // 2
    sub = C[:, c - R:c + R + 1, c - R:c + R + 1]
    side = 2 * R + 1
    flat = sub.reshape(M, side * side)
    am = np.argmax(flat, axis=1)
    pk = flat[np.arange(M), am]
    med = np.median(flat, axis=1)
    mad = np.median(np.abs(flat - med[:, None]), axis=1) + 1e-8
    snr = (pk - med) / (1.4826 * mad)
    pyi = am // side
    pxi = am % side

    for k in range(M):
        if not good_e[k]:
            continue
        iy = int(pyi[k])
        ix = int(pxi[k])
        if iy <= 0 or ix <= 0 or iy >= 2 * R or ix >= 2 * R:
            continue
        peak = float(pk[k])
        sn = float(snr[k])
        if (not np.isfinite(peak)) or (not np.isfinite(sn)):
            continue
        if peak < pthr or sn < snrmin:
            continue
        py = c - R + iy
        px = c - R + ix
        sx = _subpix(float(C[k, py, px - 1]), peak,
                     float(C[k, py, px + 1]))
        sy = _subpix(float(C[k, py - 1, px]), peak,
                     float(C[k, py + 1, px]))
        dx = float(ix - R) + sx
        dy = float(iy - R) + sy
        if not (np.isfinite(dx) and np.isfinite(dy)):
            continue
        if maxres is not None and np.hypot(dx, dy) > maxres:
            continue
        meas[ni[k], nj[k], 0] = dx
        meas[ni[k], nj[k], 1] = dy
        rawq[ni[k], nj[k]] = max(peak, 0.0) * min(max(sn, 0.0), 10.0)

    q = rawq[rawq > 0.0]
    if q.size == 0:
        return meas, np.zeros((n, n), float)
    scale = float(np.median(q)) + 1e-9
    weights = np.clip(rawq / scale, 0.0, 2.5)
    return meas, weights


def _diff_ops(n):
    if n in _DIFF_CACHE:
        return _DIFF_CACHE[n]
    N = n * n
    d2, d1 = [], []
    for i in range(n):
        for j in range(1, n - 1):
            r = np.zeros(N, float)
            r[i * n + j - 1] = 1.0
            r[i * n + j] = -2.0
            r[i * n + j + 1] = 1.0
            d2.append(r)
    for i in range(1, n - 1):
        for j in range(n):
            r = np.zeros(N, float)
            r[(i - 1) * n + j] = 1.0
            r[i * n + j] = -2.0
            r[(i + 1) * n + j] = 1.0
            d2.append(r)
    for i in range(n):
        for j in range(n - 1):
            r = np.zeros(N, float)
            r[i * n + j] = -1.0
            r[i * n + j + 1] = 1.0
            d1.append(r)
    for i in range(n - 1):
        for j in range(n):
            r = np.zeros(N, float)
            r[i * n + j] = -1.0
            r[(i + 1) * n + j] = 1.0
            d1.append(r)
    out = (np.asarray(d2, float), np.asarray(d1, float))
    _DIFF_CACHE[n] = out
    return out


def _solve_tv(meas, weights, prior, lam_prior, lam_smooth, delta):
    n = meas.shape[0]
    N = n * n
    valid = weights > 0.0
    if int(np.sum(valid)) == 0:
        return prior[:, :, 0].copy(), prior[:, :, 1].copy()

    D2, D1 = _diff_ops(n)
    P1 = D1.T @ D1
    pu = prior[:, :, 0].ravel().copy()
    pv = prior[:, :, 1].ravel().copy()
    fu = pu.copy()
    fv = pv.copy()
    wbase = weights.ravel().copy()
    wcur = wbase.copy()
    ew = np.ones(D2.shape[0], float)

    for it in range(4):
        P = D2.T @ (ew[:, None] * D2) + 1e-3 * P1
        M = np.diag(wcur + lam_prior) + lam_smooth * P
        M += np.eye(N) * 1e-9
        rhs = np.empty((N, 2), float)
        rhs[:, 0] = wcur * meas[:, :, 0].ravel() + lam_prior * pu
        rhs[:, 1] = wcur * meas[:, :, 1].ravel() + lam_prior * pv
        try:
            sol = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            sol = np.stack([pu, pv], axis=1)
        if not np.all(np.isfinite(sol)):
            sol = np.stack([pu, pv], axis=1)
        fu = sol[:, 0]
        fv = sol[:, 1]

        if it == 3:
            break
        du2 = D2 @ fu
        dv2 = D2 @ fv
        mag = np.hypot(du2, dv2)
        ew = np.ones_like(mag)
        big = mag > delta
        ew[big] = delta / mag[big]

        res = np.hypot(meas[:, :, 0].ravel() - fu,
                       meas[:, :, 1].ravel() - fv)
        rv = res[valid.ravel()]
        if rv.size >= 4:
            sc = max(float(np.median(rv)), 0.07)
            wcur = wbase / (1.0 + (res / (2.6 * sc)) ** 2)
            wcur[~valid.ravel()] = 0.0
        else:
            wcur = wbase.copy()

    return fu.reshape(n, n), fv.reshape(n, n)


def _eval_grid(field, offsets, X, Y):
    step = float(offsets[1] - offsets[0])
    start = _C0 + float(offsets[0])
    iy = (Y - start) / step
    ix = (X - start) / step
    return nd.map_coordinates(field, [iy, ix], order=3, mode='nearest')


def _coarse(pa, pb):
    n = 128
    Y, X = np.mgrid[:n, :n].astype(float)
    rr = (X - _C0) ** 2 + (Y - _C0) ** 2
    sa = float(np.percentile(pa, 99.7)) + 1e-9
    sb = float(np.percentile(pb, 99.7)) + 1e-9
    a = pa / sa
    b = pb / sb
    FB = np.fft.fft2(b - float(np.mean(b)))
    cands = [(0.0, 0.0)]
    R = 10
    c = 64
    for s in (10.0, 18.0, 32.0, 48.0):
        w = np.exp(-rr / (2.0 * s * s))
        ma = float(np.sum(w * a) / (np.sum(w) + 1e-12))
        aw = (a - ma) * w
        C = np.fft.fftshift(
            np.fft.ifft2(np.conj(np.fft.fft2(aw)) * FB).real
        )
        sub = C[c - R:c + R + 1, c - R:c + R + 1]
        iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
        py, px = c - R + iy, c - R + ix
        dx, dy = float(ix - R), float(iy - R)
        if 0 < px < n - 1:
            dx += _subpix(float(C[py, px - 1]), float(C[py, px]),
                          float(C[py, px + 1]))
        if 0 < py < n - 1:
            dy += _subpix(float(C[py - 1, px]), float(C[py, px]),
                          float(C[py + 1, px]))
        if np.isfinite(dx) and np.isfinite(dy):
            cands.append((dx, dy))

    wc = []
    for s in (8.0, 14.0):
        w = np.exp(-rr / (2.0 * s * s))
        wc.append((w, float(np.sum(w)) + 1e-12))
    best = (0.0, 0.0)
    best_score = -1e18
    for u, v in cands:
        if abs(u) > 10.5 or abs(v) > 10.5:
            continue
        bw = nd.map_coordinates(b, [Y + v, X + u], order=1, mode='nearest')
        sc = 0.0
        for w, sw in wc:
            da = a - float(np.sum(w * a) / sw)
            db = bw - float(np.sum(w * bw) / sw)
            va = float(np.sum(w * da * da))
            vb = float(np.sum(w * db * db))
            if va > 1e-12 and vb > 1e-12:
                sc += float(np.sum(w * da * db) / np.sqrt(va * vb))
        if np.isfinite(sc) and sc > best_score:
            best_score = sc
            best = (u, v)
    return best


def _sym_warp(pa, pb, fu, fv, offsets, Xg, Yg):
    U = _eval_grid(fu, offsets, Xg, Yg)
    V = _eval_grid(fv, offsets, Xg, Yg)
    Ah = nd.map_coordinates(pa, [Yg - 0.5 * V, Xg - 0.5 * U],
                            order=3, mode='nearest')
    Bh = nd.map_coordinates(pb, [Yg + 0.5 * V, Xg + 0.5 * U],
                            order=3, mode='nearest')
    return Ah, Bh


def _central_mean(fu, fv, offsets):
    ax = np.arange(59.0, 69.0)
    Xc, Yc = np.meshgrid(ax, ax)
    Uc = _eval_grid(fu, offsets, Xc, Yc)
    Vc = _eval_grid(fv, offsets, Xc, Yc)
    return float(np.mean(Uc)), float(np.mean(Vc))


def _density_central(sm, sig):
    sub = sm[16:112, 16:112]
    mx = nd.maximum_filter(sub, size=3, mode='nearest')
    cnt = int(np.sum((sub == mx) & (sub > 3.4 * sig)))
    cnt = max(cnt - 8, 0)
    return 100.0 * cnt / float(sub.size)


def _local_nonuniformity(fu, fv):
    gs = []
    for f in (fu, fv):
        dx = f[2:9, 3:9] - f[2:9, 2:8]
        dy = f[3:9, 2:9] - f[2:8, 2:9]
        gs.append(np.abs(dx).ravel())
        gs.append(np.abs(dy).ravel())
    g = np.concatenate(gs)
    g90 = float(np.percentile(g, 90)) if g.size else 0.0

    rs = []
    for f in (fu, fv):
        cx = f[2:9, 3:8] - 2.0 * f[2:9, 2:7] + f[2:9, 1:6]
        cy = f[3:8, 2:9] - 2.0 * f[2:7, 2:9] + f[1:6, 2:9]
        rs.append(np.abs(cx).ravel())
        rs.append(np.abs(cy).ravel())
    r = np.concatenate(rs)
    r85 = float(np.percentile(r, 85)) if r.size else 0.0
    return g90, r85


def estimate(A, B, G):
    pa, sma, siga = _prep(A, G)
    pb, smb, sigb = _prep(B, G)
    u0, v0 = _coarse(pa, pb)

    Yg, Xg = np.mgrid[:128, :128].astype(float)

    # Pass 1: wide windows, full displacement.
    offs1 = np.array([-42.0, -21.0, 0.0, 21.0, 42.0])
    p1 = np.empty((5, 5, 2), float)
    p1[:, :, 0] = u0
    p1[:, :, 1] = v0
    m1, w1 = _measure(pa, pb, offs1, 40, 10,
                      pthr=0.025, snrmin=2.3, maxres=None)
    f1u, f1v = _solve_tv(m1, w1, p1, 0.020, 0.040, 0.28)
    f1u = np.clip(f1u, -12.0, 12.0)
    f1v = np.clip(f1v, -12.0, 12.0)

    # Pass 2: symmetric half-warp, medium windows.
    Ah1, Bh1 = _sym_warp(pa, pb, f1u, f1v, offs1, Xg, Yg)
    offs2 = np.array([-39.0, -26.0, -13.0, 0.0, 13.0, 26.0, 39.0])
    g2 = _C0 + offs2
    X2, Y2 = np.meshgrid(g2, g2)
    p2 = np.empty((7, 7, 2), float)
    p2[:, :, 0] = _eval_grid(f1u, offs1, X2, Y2)
    p2[:, :, 1] = _eval_grid(f1v, offs1, X2, Y2)
    m2, w2 = _measure(Ah1, Bh1, offs2, 26, 6,
                      pthr=0.034, snrmin=2.5, maxres=5.0)
    m2[:, :, 0] += p2[:, :, 0]
    m2[:, :, 1] += p2[:, :, 1]
    f2u, f2v = _solve_tv(m2, w2, p2, 0.100, 0.050, 0.22)
    f2u = np.clip(f2u, -12.0, 12.0)
    f2v = np.clip(f2v, -12.0, 12.0)

    # Pass 3: symmetric half-warp, tight 16-px lattice.
    Ah2, Bh2 = _sym_warp(pa, pb, f2u, f2v, offs2, Xg, Yg)
    offs3 = np.array([-40.0, -32.0, -24.0, -16.0, -8.0, 0.0,
                      8.0, 16.0, 24.0, 32.0, 40.0])
    g3 = _C0 + offs3
    X3, Y3 = np.meshgrid(g3, g3)
    p3 = np.empty((11, 11, 2), float)
    p3[:, :, 0] = _eval_grid(f2u, offs2, X3, Y3)
    p3[:, :, 1] = _eval_grid(f2v, offs2, X3, Y3)
    m3, w3 = _measure(Ah2, Bh2, offs3, 16, 4,
                      pthr=0.044, snrmin=2.7, maxres=2.2)
    m3[:, :, 0] += p3[:, :, 0]
    m3[:, :, 1] += p3[:, :, 1]
    f3u, f3v = _solve_tv(m3, w3, p3, 0.240, 0.085, 0.16)
    f3u = np.clip(f3u, -12.0, 12.0)
    f3v = np.clip(f3v, -12.0, 12.0)

    ut, vt = _central_mean(f3u, f3v, offs3)
    u, v = ut, vt

    # Evidence for genuine central non-uniformity, not just smooth motion.
    u2, v2 = _central_mean(f2u, f2v, offs2)
    mismatch = float(np.hypot(ut - u2, vt - v2))
    g90, r85 = _local_nonuniformity(f3u, f3v)
    rho = 0.5 * (_density_central(sma, siga) +
                 _density_central(smb, sigb))

    gfeat = float(np.clip((g90 - 0.35) / 0.70, 0.0, 1.0))
    rfeat = float(np.clip((r85 - 0.16) / 0.40, 0.0, 1.0))
    mfeat = float(np.clip((mismatch - 0.06) / 0.18, 0.0, 1.0))
    evidence = max(rfeat, 0.8 * gfeat, mfeat)
    densgate = float(np.clip((rho - 1.2) / 2.0, 0.0, 1.0))

    Ah3 = None
    Bh3 = None

    if evidence > 0.10 and densgate > 0.05:
        Ah3, Bh3 = _sym_warp(pa, pb, f3u, f3v, offs3, Xg, Yg)
        offs4 = np.array([-18.0, -12.0, -6.0, 0.0, 6.0, 12.0, 18.0])
        g4 = _C0 + offs4
        X4, Y4 = np.meshgrid(g4, g4)
        p4 = np.empty((7, 7, 2), float)
        p4[:, :, 0] = _eval_grid(f3u, offs3, X4, Y4)
        p4[:, :, 1] = _eval_grid(f3v, offs3, X4, Y4)
        m4, w4 = _measure(Ah3, Bh3, offs4, 12, 3,
                          pthr=0.048, snrmin=2.7, maxres=1.8)

        cw = w4[2:5, 2:5]
        wc = float(np.sum(cw))
        nvalid = int(np.sum(cw > 0.0))
        qual = float(np.clip((wc - 1.5) / 6.0, 0.0, 1.0))

        if nvalid >= 4 and qual > 0.10:
            vv = cw > 0.0
            r2 = m4[2:5, 2:5, 0] ** 2 + m4[2:5, 2:5, 1] ** 2
            if np.any(vv):
                resrms = float(np.sqrt(np.sum(cw[vv] * r2[vv]) /
                                       (np.sum(cw[vv]) + 1e-12)))
            else:
                resrms = 0.0
            resgate = float(np.clip((resrms - 0.035) / 0.12, 0.0, 1.0))

            m4[:, :, 0] += p4[:, :, 0]
            m4[:, :, 1] += p4[:, :, 1]
            f4u, f4v = _solve_tv(m4, w4, p4, 0.140, 0.055, 0.12)
            f4u = np.clip(f4u, -12.0, 12.0)
            f4v = np.clip(f4v, -12.0, 12.0)
            us, vs = _central_mean(f4u, f4v, offs4)

            alpha = evidence * densgate * qual * resgate
            alpha = float(np.clip(0.90 * alpha, 0.0, 0.90))
            diff = abs(us - ut) + abs(vs - vt) if (
                np.isfinite(us) and np.isfinite(vs)) else 99.0
            if alpha > 0.06 and diff > 0.03 and diff < 1.5:
                u = (1.0 - alpha) * ut + alpha * us
                v = (1.0 - alpha) * vt + alpha * vs

    # Dense, strongly non-uniform flow: resolve the central 10x10
    # with 10-pixel windows sampled on a 1-pixel lattice.  The measured
    # values are residual corrections about the already warped f3 field.
    if evidence > 0.35 and rho > 2.8:
        if Ah3 is None:
            Ah3, Bh3 = _sym_warp(pa, pb, f3u, f3v, offs3, Xg, Yg)
        offs_m = np.arange(-4.0, 5.0, 1.0)
        mm, wm = _measure(Ah3, Bh3, offs_m, 10, 4,
                          pthr=0.040, snrmin=2.6, maxres=2.4)
        gy, gx = np.meshgrid(offs_m, offs_m, indexing='ij')
        gw = np.exp(-(gx * gx + gy * gy) / (2.0 * 2.0 * 2.0))
        ww = wm * gw
        valid = wm > 0.0
        cov = float(np.mean(valid))
        sw = float(np.sum(ww))
        if sw > 1e-9:
            du = float(np.sum(ww * mm[:, :, 0]) / sw)
            dv = float(np.sum(ww * mm[:, :, 1]) / sw)
            neff = sw * sw / (float(np.sum(ww * ww)) + 1e-12)
            conf = (float(np.clip((neff - 3.0) / 9.0, 0.0, 1.0)) *
                    float(np.clip((cov - 0.30) / 0.45, 0.0, 1.0)))
            if (conf > 0.08 and np.isfinite(du) and np.isfinite(dv) and
                    abs(du) + abs(dv) < 0.80):
                um, vm = ut + du, vt + dv
                am = float(np.clip(0.85 * conf, 0.0, 0.85))
                u = (1.0 - am) * u + am * um
                v = (1.0 - am) * v + am * vm

    if (not np.isfinite(u)) or (not np.isfinite(v)):
        u, v = float(u0), float(v0)
    if u * u + v * v > 16.0 * 16.0:
        u, v = float(u0), float(v0)
    if abs(u - u0) + abs(v - v0) > 13.0:
        u, v = float(u0), float(v0)
    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))
