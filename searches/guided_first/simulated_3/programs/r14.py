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
        return meas, rawq
    scale = float(np.median(q)) + 1e-9
    weights = np.clip(rawq / scale, 0.0, 2.5)
    return meas, weights


def _diff_ops(n):
    if n in _DIFF_CACHE:
        return _DIFF_CACHE[n]
    N = n * n
    d2 = []
    d1 = []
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


def _density(sm, sig):
    sub = sm[16:112, 16:112]
    mx = nd.maximum_filter(sub, size=3, mode='nearest')
    cnt = int(np.sum((sub == mx) & (sub > 3.2 * sig)))
    cnt = max(cnt - 12, 0)
    return 100.0 * cnt / float(sub.size)


def estimate(A, B, G):
    pa, sma, siga = _prep(A, G)
    pb, smb, sigb = _prep(B, G)
    u0, v0 = _coarse(pa, pb)

    rho = 0.5 * (_density(sma, siga) + _density(smb, sigb))
    t = float(np.clip((rho - 2.0) / 6.0, 0.0, 1.0))

    W1 = 2 * int(round((36.0 + 4.0 * t) / 2.0))
    W2 = 26
    if t < 0.50:
        W3 = 18
        offs3 = np.array([-40.0, -30.0, -20.0, -10.0, 0.0,
                          10.0, 20.0, 30.0, 40.0])
    else:
        W3 = 16
        offs3 = np.array([-40.0, -32.0, -24.0, -16.0, -8.0, 0.0,
                          8.0, 16.0, 24.0, 32.0, 40.0])

    Yg, Xg = np.mgrid[:128, :128].astype(float)

    # Pass 1: wide windows and full displacement.
    offs1 = np.array([-42.0, -21.0, 0.0, 21.0, 42.0])
    p1 = np.empty((5, 5, 2), float)
    p1[:, :, 0] = u0
    p1[:, :, 1] = v0
    m1, w1 = _measure(pa, pb, offs1, W1, 10,
                      pthr=0.024, snrmin=2.3, maxres=None)
    f1u, f1v = _solve_tv(m1, w1, p1, 0.020, 0.040, 0.28)
    f1u = np.clip(f1u, -12.0, 12.0)
    f1v = np.clip(f1v, -12.0, 12.0)

    U1 = _eval_grid(f1u, offs1, Xg, Yg)
    V1 = _eval_grid(f1v, offs1, Xg, Yg)
    bw1 = nd.map_coordinates(pb, [Yg + V1, Xg + U1],
                             order=3, mode='nearest')

    # Pass 2: medium windows measure the residual after the first warp.
    offs2 = np.array([-39.0, -26.0, -13.0, 0.0, 13.0, 26.0, 39.0])
    g2 = _C0 + offs2
    X2, Y2 = np.meshgrid(g2, g2)
    p2 = np.empty((7, 7, 2), float)
    p2[:, :, 0] = _eval_grid(f1u, offs1, X2, Y2)
    p2[:, :, 1] = _eval_grid(f1v, offs1, X2, Y2)
    m2, w2 = _measure(pa, bw1, offs2, W2, 6,
                      pthr=0.034, snrmin=2.5, maxres=5.0)
    m2[:, :, 0] += p2[:, :, 0]
    m2[:, :, 1] += p2[:, :, 1]
    f2u, f2v = _solve_tv(m2, w2, p2, 0.100, 0.050, 0.22)
    f2u = np.clip(f2u, -12.0, 12.0)
    f2v = np.clip(f2v, -12.0, 12.0)

    U2 = _eval_grid(f2u, offs2, Xg, Yg)
    V2 = _eval_grid(f2v, offs2, Xg, Yg)
    bw2 = nd.map_coordinates(pb, [Yg + V2, Xg + U2],
                             order=3, mode='nearest')

    # Pass 3: fine lattice, density-adaptive aperture and edge-preserving solve.
    g3 = _C0 + offs3
    X3, Y3 = np.meshgrid(g3, g3)
    p3 = np.empty((len(offs3), len(offs3), 2), float)
    p3[:, :, 0] = _eval_grid(f2u, offs2, X3, Y3)
    p3[:, :, 1] = _eval_grid(f2v, offs2, X3, Y3)
    m3, w3 = _measure(pa, bw2, offs3, W3, 4,
                      pthr=0.042, snrmin=2.7, maxres=2.4)
    m3[:, :, 0] += p3[:, :, 0]
    m3[:, :, 1] += p3[:, :, 1]

    lam_prior3 = 0.30 + (0.24 - 0.30) * t
    lam_smooth3 = 0.065 + (0.085 - 0.065) * t
    delta3 = 0.28 + (0.16 - 0.28) * t
    f3u, f3v = _solve_tv(m3, w3, p3, lam_prior3, lam_smooth3, delta3)
    f3u = np.clip(f3u, -12.0, 12.0)
    f3v = np.clip(f3v, -12.0, 12.0)

    # Pass 4: conservative final residual correction.
    U3 = _eval_grid(f3u, offs3, Xg, Yg)
    V3 = _eval_grid(f3v, offs3, Xg, Yg)
    bw3 = nd.map_coordinates(pb, [Yg + V3, Xg + U3],
                             order=3, mode='nearest')
    p4 = np.empty_like(p3)
    p4[:, :, 0] = _eval_grid(f3u, offs3, X3, Y3)
    p4[:, :, 1] = _eval_grid(f3v, offs3, X3, Y3)
    W4 = W3 + 2
    m4, w4 = _measure(pa, bw3, offs3, W4, 3,
                      pthr=0.036, snrmin=2.6, maxres=0.95)
    m4[:, :, 0] += p4[:, :, 0]
    m4[:, :, 1] += p4[:, :, 1]
    f4u, f4v = _solve_tv(m4, w4, p4, 0.65,
                         1.15 * lam_smooth3, max(0.14, delta3))
    f4u = np.clip(f4u, -12.0, 12.0)
    f4v = np.clip(f4v, -12.0, 12.0)

    ax = np.arange(59.0, 69.0)
    Xc, Yc = np.meshgrid(ax, ax)
    Uc = _eval_grid(f4u, offs3, Xc, Yc)
    Vc = _eval_grid(f4v, offs3, Xc, Yc)
    u = float(np.mean(Uc))
    v = float(np.mean(Vc))

    if (not np.isfinite(u)) or (not np.isfinite(v)):
        u, v = float(u0), float(v0)
    if u * u + v * v > 16.0 * 16.0:
        u, v = float(u0), float(v0)
    if abs(u - u0) + abs(v - v0) > 13.0:
        u, v = float(u0), float(v0)
    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))
