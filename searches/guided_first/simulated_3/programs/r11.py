import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    raw = np.asarray(I, float) - np.asarray(G, float)
    hp = raw - nd.gaussian_filter(raw, 4.0, mode='nearest')
    sm = nd.gaussian_filter(hp, 0.45, mode='nearest')
    neg = sm[sm < 0.0]
    if neg.size > 200:
        sig = -float(np.median(neg)) / 0.67448975
    else:
        med = float(np.median(sm))
        sig = 1.4826 * float(np.median(np.abs(sm - med)))
    sig = max(sig, 1e-6)
    return np.maximum(sm - 0.70 * sig, 0.0)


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


def _corr_vec(A, B, win, R):
    W = A.shape[0]
    sw = float(np.sum(win)) + 1e-12
    ma = float(np.sum(win * A) / sw)
    mb = float(np.sum(win * B) / sw)
    aa = (A - ma) * win
    bb = (B - mb) * win
    ea = float(np.sum(aa * aa))
    eb = float(np.sum(bb * bb))
    if ea < 1e-14 or eb < 1e-14:
        return None
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    ) / np.sqrt(ea * eb)
    c = W // 2
    sub = C[c - R:c + R + 1, c - R:c + R + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    if iy == 0 or ix == 0 or iy == 2 * R or ix == 2 * R:
        return None
    py, px = c - R + iy, c - R + ix
    peak = float(C[py, px])
    med = float(np.median(sub))
    mad = float(np.median(np.abs(sub - med))) + 1e-7
    snr = (peak - med) / (1.4826 * mad)
    if not (np.isfinite(peak) and np.isfinite(snr)):
        return None
    sx = _subpix(float(C[py, px - 1]), peak, float(C[py, px + 1]))
    sy = _subpix(float(C[py - 1, px]), peak, float(C[py + 1, px]))
    return float(ix - R) + sx, float(iy - R) + sy, peak, snr


def _measure(pa, pb, offsets, W, R, pthr, snrmin, maxres=None):
    n = len(offsets)
    meas = np.zeros((n, n, 2), float)
    rawq = np.zeros((n, n), float)
    win = np.outer(np.hanning(W), np.hanning(W))
    for iy, oy in enumerate(offsets):
        for ix, ox in enumerate(offsets):
            cx, cy = 63.5 + ox, 63.5 + oy
            x0 = int(round(cx - (W - 1) / 2.0))
            y0 = int(round(cy - (W - 1) / 2.0))
            if x0 < 0 or y0 < 0 or x0 + W > 128 or y0 + W > 128:
                continue
            A = pa[y0:y0 + W, x0:x0 + W]
            B = pb[y0:y0 + W, x0:x0 + W]
            out = _corr_vec(A, B, win, R)
            if out is None:
                continue
            dx, dy, pk, sn = out
            if pk < pthr or sn < snrmin:
                continue
            if maxres is not None and np.hypot(dx, dy) > maxres:
                continue
            meas[iy, ix, 0] = dx
            meas[iy, ix, 1] = dy
            rawq[iy, ix] = max(pk, 0.0) * min(max(sn, 0.0), 10.0)
    q = rawq[rawq > 0.0]
    if q.size == 0:
        return meas, np.zeros((n, n), float)
    scale = float(np.median(q)) + 1e-9
    weights = np.clip(rawq / scale, 0.0, 2.5)
    return meas, weights


def _solve_pair(meas, weights, prior, lam_prior, lam_smooth, gross_thr):
    n = meas.shape[0]
    valid = weights > 0.0
    if int(np.sum(valid)) == 0:
        return prior[:, :, 0].copy(), prior[:, :, 1].copy()
    N = n * n
    rows = []
    for i in range(n):
        for j in range(1, n - 1):
            row = np.zeros(N, float)
            row[i * n + j - 1] = 1.0
            row[i * n + j] = -2.0
            row[i * n + j + 1] = 1.0
            rows.append(row)
    for i in range(1, n - 1):
        for j in range(n):
            row = np.zeros(N, float)
            row[(i - 1) * n + j] = 1.0
            row[i * n + j] = -2.0
            row[(i + 1) * n + j] = 1.0
            rows.append(row)
    D = np.asarray(rows, float)
    P = D.T @ D

    def solve(w):
        M = np.diag(w.ravel() + lam_prior) + lam_smooth * P
        M += np.eye(N) * 1e-9
        rhs = np.empty((N, 2), float)
        for k in range(2):
            rhs[:, k] = (
                w * meas[:, :, k] + lam_prior * prior[:, :, k]
            ).ravel()
        sol = np.linalg.solve(M, rhs)
        return sol[:, 0].reshape(n, n), sol[:, 1].reshape(n, n)

    fu, fv = solve(weights)
    if int(np.sum(valid)) >= 6:
        res = np.hypot(meas[:, :, 0] - fu, meas[:, :, 1] - fv)
        med = float(np.median(res[valid]))
        thr = max(gross_thr, 4.0 * med + 0.12)
        gross = valid & (res > thr)
        if np.any(gross):
            w2 = weights.copy()
            w2[gross] *= 0.025
            fu, fv = solve(w2)
    return fu, fv


def _eval_grid(field, offsets, X, Y):
    step = float(offsets[1] - offsets[0])
    start = 63.5 + float(offsets[0])
    iy = (Y - start) / step
    ix = (X - start) / step
    return nd.map_coordinates(field, [iy, ix], order=3, mode='nearest')


def _coarse(pa, pb):
    n = 128
    Y, X = np.mgrid[:n, :n].astype(float)
    rr = (X - 63.5) ** 2 + (Y - 63.5) ** 2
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


def estimate(A, B, G):
    pa = _prep(A, G)
    pb = _prep(B, G)
    u0, v0 = _coarse(pa, pb)

    Yg, Xg = np.mgrid[:128, :128].astype(float)

    # Pass 1: wide overlapping windows, total displacement.
    offs1 = np.array([-44.0, -22.0, 0.0, 22.0, 44.0])
    p1 = np.empty((5, 5, 2), float)
    p1[:, :, 0] = u0
    p1[:, :, 1] = v0
    m1, w1 = _measure(
        pa, pb, offs1, 36, 10, pthr=0.028, snrmin=2.5, maxres=None
    )
    f1u, f1v = _solve_pair(m1, w1, p1, 0.02, 0.040, 1.30)
    f1u = np.clip(f1u, -12.0, 12.0)
    f1v = np.clip(f1v, -12.0, 12.0)

    U1 = _eval_grid(f1u, offs1, Xg, Yg)
    V1 = _eval_grid(f1v, offs1, Xg, Yg)
    bw1 = nd.map_coordinates(
        pb, [Yg + V1, Xg + U1], order=3, mode='nearest'
    )

    # Pass 2: medium windows measuring the residual after warping.
    offs2 = np.array([-42.0, -28.0, -14.0, 0.0, 14.0, 28.0, 42.0])
    g2 = 63.5 + offs2
    X2, Y2 = np.meshgrid(g2, g2)
    p2u = _eval_grid(f1u, offs1, X2, Y2)
    p2v = _eval_grid(f1v, offs1, X2, Y2)
    p2 = np.stack([p2u, p2v], axis=-1)
    m2, w2 = _measure(
        pa, bw1, offs2, 26, 6, pthr=0.040, snrmin=2.8, maxres=5.0
    )
    m2[:, :, 0] += p2u
    m2[:, :, 1] += p2v
    f2u, f2v = _solve_pair(m2, w2, p2, 0.12, 0.035, 0.90)
    f2u = np.clip(f2u, -12.0, 12.0)
    f2v = np.clip(f2v, -12.0, 12.0)

    U2 = _eval_grid(f2u, offs2, Xg, Yg)
    V2 = _eval_grid(f2v, offs2, Xg, Yg)
    bw2 = nd.map_coordinates(
        pb, [Yg + V2, Xg + U2], order=3, mode='nearest'
    )

    # Pass 3: small windows close to the 10x10 target scale.
    offs3 = np.array(
        [-40.0, -30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 40.0]
    )
    g3 = 63.5 + offs3
    X3, Y3 = np.meshgrid(g3, g3)
    p3u = _eval_grid(f2u, offs2, X3, Y3)
    p3v = _eval_grid(f2v, offs2, X3, Y3)
    p3 = np.stack([p3u, p3v], axis=-1)
    m3, w3 = _measure(
        pa, bw2, offs3, 18, 4, pthr=0.055, snrmin=3.0, maxres=2.4
    )
    m3[:, :, 0] += p3u
    m3[:, :, 1] += p3v
    f3u, f3v = _solve_pair(m3, w3, p3, 0.35, 0.060, 0.60)
    f3u = np.clip(f3u, -12.0, 12.0)
    f3v = np.clip(f3v, -12.0, 12.0)

    # Mean over the central ten-by-ten pixel block (indices 59..68).
    ax = np.arange(59.0, 69.0)
    Xc, Yc = np.meshgrid(ax, ax)
    Uc = _eval_grid(f3u, offs3, Xc, Yc)
    Vc = _eval_grid(f3v, offs3, Xc, Yc)
    u = float(np.mean(Uc))
    v = float(np.mean(Vc))

    if (not np.isfinite(u)) or (not np.isfinite(v)):
        u, v = float(u0), float(v0)
    if u * u + v * v > 16.0 * 16.0:
        u, v = float(u0), float(v0)
    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))
