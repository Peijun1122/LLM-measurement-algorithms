import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

_N = 96
_R = 48.0
_WC = {}
_OFFS = np.array([[-1, -1], [-1, 0], [-1, 1],
                  [0, -1], [0, 0], [0, 1],
                  [1, -1], [1, 0], [1, 1]], float)


def _weight(n, sig):
    key = (int(n), round(float(sig), 4))
    w = _WC.get(key)
    if w is None:
        fy = np.fft.fftfreq(n)[:, None]
        fx = np.fft.rfftfreq(n)[None, :]
        h = np.exp(-4.0 * np.pi * np.pi * float(sig) ** 2 * (fy * fy + fx * fx))
        col = np.ones(n // 2 + 1)
        col[1:-1] = 2.0
        w = h * col[None, :]
        w[0, 0] = 0.0
        _WC[key] = w
    return w


def _scores(cands, x, y, t, ch, sig=1.0, n=_N, chunk=14):
    """Summed polarity-separated Gaussian-smoothed image energy."""
    cands = np.asarray(cands, float).reshape(-1, 2)
    K = cands.shape[0]
    out = np.zeros(K)
    if K == 0 or t.size == 0:
        return out
    W = _weight(n, sig)
    R = n * 0.5
    NN = n * n
    BNN = 2 * NN
    xs, ys, ts = x[None, :], y[None, :], t[None, :]
    for s0 in range(0, K, chunk):
        s1 = min(K, s0 + chunk)
        B = s1 - s0
        X = xs - cands[s0:s1, 0][:, None] * ts + R
        Y = ys - cands[s0:s1, 1][:, None] * ts + R
        ix = np.floor(X).astype(np.int64)
        iy = np.floor(Y).astype(np.int64)
        ax = X - ix
        ay = Y - iy
        ok = (ix >= 0) & (ix < n - 1) & (iy >= 0) & (iy < n - 1)
        if not np.any(ok):
            continue
        bb, ee = np.nonzero(ok)
        ixv = ix[bb, ee]
        iyv = iy[bb, ee]
        fx = ax[bb, ee]
        fy = ay[bb, ee]
        base = bb.astype(np.int64) * BNN + ch[ee] * NN + iyv * n + ixv
        H = np.bincount(base, (1.0 - fx) * (1.0 - fy), B * BNN)
        H += np.bincount(base + 1, fx * (1.0 - fy), B * BNN)
        H += np.bincount(base + n, (1.0 - fx) * fy, B * BNN)
        H += np.bincount(base + n + 1, fx * fy, B * BNN)
        F = np.fft.rfft2(H.reshape(B, 2, n, n), axes=(2, 3))
        F[:, :, 0, 0] = 0.0
        P = F.real * F.real + F.imag * F.imag
        out[s0:s1] = np.sum(P * W[None, None, :, :], axis=(1, 2, 3))
    return out


def _moments(x, y, t, ch, u, v, sig, n=_N):
    """Score, gradient and Hessian of the polarity-separated sharpness."""
    NN = n * n
    R = n * 0.5
    X = x - u * t + R
    Y = y - v * t + R
    ix = np.floor(X).astype(np.int64)
    iy = np.floor(Y).astype(np.int64)
    ax = X - ix
    ay = Y - iy
    ok = (ix >= 0) & (ix < n - 1) & (iy >= 0) & (iy < n - 1)
    if not np.any(ok):
        return 0.0, 0.0, 0.0, 0.0, 0.0, -1.0
    idx = iy[ok] * n + ix[ok]
    chv = ch[ok]
    fx = ax[ok]
    fy = ay[ok]
    tt = t[ok]
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy
    total = 6 * NN
    H = np.zeros(total)
    off0 = chv * (3 * NN) + idx
    powers = (np.ones_like(tt), tt, tt * tt)
    for l in range(3):
        ww = powers[l]
        off = off0 + l * NN
        H += np.bincount(off, ww * w00, total)
        H += np.bincount(off + 1, ww * w10, total)
        H += np.bincount(off + n, ww * w01, total)
        H += np.bincount(off + n + 1, ww * w11, total)
    F = np.fft.rfft2(H.reshape(2, 3, n, n), axes=(2, 3))
    F0 = F[:, 0]
    F1 = F[:, 1]
    F2 = F[:, 2]
    W = _weight(n, sig)[None, :, :]
    kx = (2.0 * np.pi * np.fft.rfftfreq(n))[None, None, :]
    ky = (2.0 * np.pi * np.fft.fftfreq(n))[None, :, None]
    kx2 = kx * kx
    ky2 = ky * ky
    kxy = kx * ky
    a0 = F0.real * F0.real + F0.imag * F0.imag
    a1 = F1.real * F1.real + F1.imag * F1.imag
    c1 = np.conj(F0) * F1
    c2 = np.conj(F0) * F2
    score = float(np.sum(a0 * W))
    gu = float(2.0 * np.sum((-kx * c1.imag) * W))
    gv = float(2.0 * np.sum((-ky * c1.imag) * W))
    Huu = float(2.0 * np.sum((kx2 * a1 - kx2 * c2.real) * W))
    Hvv = float(2.0 * np.sum((ky2 * a1 - ky2 * c2.real) * W))
    Huv = float(2.0 * np.sum((kxy * a1 - kxy * c2.real) * W))
    return gu, gv, Huu, Huv, Hvv, score


def _newton(x, y, t, ch, u, v, sig, Tm, iters=2):
    u = float(np.clip(u, -800.0, 800.0))
    v = float(np.clip(v, -800.0, 800.0))
    for _ in range(iters):
        gu, gv, Huu, Huv, Hvv, sc = _moments(x, y, t, ch, u, v, sig)
        H = np.array([[Huu, Huv], [Huv, Hvv]], float)
        lam, V = np.linalg.eigh(H)
        mx = max(float(np.max(np.abs(lam))), 1e-30)
        floor = max(1e-10 * mx, 1e-30)
        lam = np.where(lam < -floor, lam, -np.maximum(floor, 0.05 * mx))
        g = np.array([gu, gv], float)
        step = -(V @ ((V.T @ g) / lam))
        nrm = float(np.hypot(step[0], step[1]))
        if not np.isfinite(nrm) or nrm < 0.04:
            break
        cap = min(180.0, 1.5 * float(sig) / max(Tm, 1e-6))
        if nrm > cap:
            step *= cap / nrm
        u = float(np.clip(u + step[0], -800.0, 800.0))
        v = float(np.clip(v + step[1], -800.0, 800.0))
        if float(np.hypot(step[0], step[1])) < 0.03:
            break
    return u, v


def _pick(cands, scores, m, radius):
    if cands.size == 0:
        return np.zeros((0, 2))
    order = np.argsort(-scores)
    out = []
    r2 = radius * radius
    for i in order:
        if not np.isfinite(scores[i]):
            continue
        c = cands[i]
        if all((c[0] - q[0]) ** 2 + (c[1] - q[1]) ** 2 >= r2 for q in out):
            out.append(np.array(c, float))
            if len(out) >= m:
                break
    return np.asarray(out, float) if out else np.zeros((0, 2))


def _merge(parts, radius):
    out = []
    r2 = radius * radius
    for arr in parts:
        if arr is None or np.size(arr) == 0:
            continue
        for q in np.asarray(arr, float).reshape(-1, 2):
            if all((q[0] - z[0]) ** 2 + (q[1] - z[1]) ** 2 >= r2 for z in out):
                out.append(q.copy())
    return np.asarray(out, float) if out else np.zeros((0, 2))


def _phase(x, y, t):
    if t.size < 16:
        return 0.0, 0.0
    neg, pos = t < 0.0, t >= 0.0
    if not np.any(neg) or not np.any(pos):
        return 0.0, 0.0
    win = np.outer(np.hanning(64), np.hanning(64))

    def hist(m):
        return np.histogram2d(
            y[m], x[m], bins=64, range=[[-32.0, 32.0], [-32.0, 32.0]]
        )[0] * win

    A, B = hist(neg), hist(pos)
    F = np.fft.fft2(B) * np.conj(np.fft.fft2(A))
    C = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
    j, i = np.unravel_index(C.argmax(), C.shape)
    j = (j + 32) % 64 - 32
    i = (i + 32) % 64 - 32
    dt = float(t[pos].mean() - t[neg].mean())
    if abs(dt) < 1e-9:
        return 0.0, 0.0
    u, v = i / dt, j / dt
    r = np.hypot(u, v)
    if r > 800.0:
        u *= 800.0 / r
        v *= 800.0 / r
    return float(u), float(v)


def _pair_votes(x, y, t, p):
    E = t.size
    if E < 30:
        return np.zeros((0, 2))
    span = float(t[-1] - t[0])
    if span <= 1e-8:
        return np.zeros((0, 2))
    M = min(E, 1200)
    sel = np.linspace(0, E - 1, M).astype(np.int64) if E > M else np.arange(E)
    xs, ys, ts, ps = x[sel], y[sel], t[sel], (p[sel] > 0)
    VMAX, BW, NB = 850.0, 20.0, 85
    hist = np.zeros(NB * NB)
    cols = np.arange(M)
    dtmin = 0.14 * span
    block = 128
    for i0 in range(0, M, block):
        i1 = min(M, i0 + block)
        rows = np.arange(i0, i1)
        dt = ts[None, :] - ts[rows, None]
        valid = cols[None, :] > rows[:, None]
        valid &= dt >= dtmin
        valid &= ps[None, :] == ps[rows, None]
        if not np.any(valid):
            continue
        inv = 1.0 / np.maximum(dt, 1e-9)
        du = (xs[None, :] - xs[rows, None]) * inv
        dv = (ys[None, :] - ys[rows, None]) * inv
        valid &= (du > -VMAX) & (du < VMAX) & (dv > -VMAX) & (dv < VMAX)
        if not np.any(valid):
            continue
        iu = np.clip(np.floor((du + VMAX) / BW).astype(np.int64), 0, NB - 1)
        iv = np.clip(np.floor((dv + VMAX) / BW).astype(np.int64), 0, NB - 1)
        hist += np.bincount((iu * NB + iv)[valid], minlength=NB * NB)
    hist = hist.reshape(NB, NB)
    if hist.sum() < 20.0:
        return np.zeros((0, 2))
    wh = gaussian_filter(hist, 1.15, mode='constant')
    bg = gaussian_filter(hist, 8.0, mode='constant')
    ratio = wh / (bg + 6.0)

    def peaks(score, count):
        mx = maximum_filter(score, size=5, mode='constant')
        cand = np.argwhere((score >= mx - 1e-12) & (score > 0.0))
        if cand.size == 0:
            return []
        vals = score[cand[:, 0], cand[:, 1]]
        order = np.argsort(-vals)
        out = []
        for k in order:
            i, j = int(cand[k, 0]), int(cand[k, 1])
            vel = (-VMAX + (i + 0.5) * BW, -VMAX + (j + 0.5) * BW)
            if all((vel[0] - q[0]) ** 2 + (vel[1] - q[1]) ** 2 > 55.0 ** 2
                   for q in out):
                out.append(vel)
                if len(out) >= count:
                    break
        return out

    pk = []
    for q in peaks(wh, 5) + peaks(ratio, 5):
        if all((q[0] - z[0]) ** 2 + (q[1] - z[1]) ** 2 > 42.0 ** 2 for z in pk):
            pk.append(q)
    return np.asarray(pk, float) if pk else np.zeros((0, 2))


def estimate(x, y, t, p):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    t = np.asarray(t, float)
    p = np.asarray(p)
    E = t.size
    if E < 16:
        return 0.0, 0.0
    ch = (p > 0).astype(np.int64)
    Tm = max(float(np.abs(t).max()), 1e-6)

    tc = t - t.mean()
    d = float(tc @ tc)
    if d < 1e-16:
        ur = vr = 0.0
    else:
        ur = float(np.clip((tc @ x) / d, -800.0, 800.0))
        vr = float(np.clip((tc @ y) / d, -800.0, 800.0))
    up, vp = _phase(x, y, t)
    base = np.array([[0.0, 0.0], [ur, vr], [up, vp]], float)
    pv = _pair_votes(x, y, t, p)

    # Stratified search subset.
    if E > 3000:
        ii = np.linspace(0, E - 1, 3000).astype(np.int64)
        xs, ys, ts, cs = x[ii], y[ii], t[ii], ch[ii]
    else:
        xs, ys, ts, cs = x, y, t, ch

    vals = np.arange(-700.0, 701.0, 50.0)
    U, V = np.meshgrid(vals, vals, indexing='ij')
    grid = np.column_stack((U.ravel(), V.ravel()))
    extra = np.vstack([base] + ([pv] if pv.size else []))
    allc = np.vstack([grid, extra])

    sc_sharp = _scores(allc, xs, ys, ts, cs, sig=1.2, chunk=14)
    p1 = _pick(allc, sc_sharp, 5, 70.0)
    sc_broad = _scores(grid, xs, ys, ts, cs, sig=2.5, chunk=14)
    p2 = _pick(grid, sc_broad, 3, 110.0)

    p3 = np.zeros((0, 2))
    centre = (x * x + y * y) < 22.0 * 22.0
    if int(centre.sum()) >= 120:
        xc, yc, tc2, cc = x[centre], y[centre], t[centre], ch[centre]
        if tc2.size > 1400:
            kk = np.linspace(0, tc2.size - 1, 1400).astype(np.int64)
            xc, yc, tc2, cc = xc[kk], yc[kk], tc2[kk], cc[kk]
        vc = np.arange(-600.0, 601.0, 100.0)
        UC, VC = np.meshgrid(vc, vc, indexing='ij')
        cg = np.column_stack((UC.ravel(), VC.ravel()))
        cg = np.vstack([cg, base])
        sc3 = _scores(cg, xc, yc, tc2, cc, sig=1.5, chunk=14)
        p3 = _pick(cg, sc3, 2, 95.0)

    pvp = np.zeros((0, 2))
    if pv.size:
        pvs = _scores(pv, xs, ys, ts, cs, sig=1.5, chunk=10)
        pvp = _pick(pv, pvs, 2, 45.0)

    starts = _merge([p1, p2, pvp, p3, base], 12.0)
    if starts.shape[0] > 11:
        starts = starts[:11]

    # Analytic multiscale Newton refinement on the subset.
    refined = []
    for u0, v0 in starts:
        u, v = _newton(xs, ys, ts, cs, float(u0), float(v0), 2.2, Tm, iters=1)
        u, v = _newton(xs, ys, ts, cs, u, v, 1.30, Tm, iters=2)
        refined.append((u, v))
    refined = np.asarray(refined, float)
    rsc = _scores(refined, xs, ys, ts, cs, sig=1.0, chunk=12)
    order = np.argsort(-rsc)
    top = refined[order[:4]]

    # Full-event continuous polishing at the final sharpness.
    polished = []
    for u0, v0 in top[:3]:
        u, v = _newton(x, y, t, ch, float(u0), float(v0), 1.0, Tm, iters=3)
        polished.append((u, v))
    polished = np.asarray(polished, float)

    cand = np.vstack([polished, top, p1[:2], base])
    fsc = _scores(cand, x, y, t, ch, sig=1.0, chunk=12)
    zsc = _scores(np.array([[0.0, 0.0]]), x, y, t, ch, sig=1.0, chunk=1)[0]
    if float(np.max(fsc)) < float(zsc):
        return 0.0, 0.0
    best = cand[int(np.argmax(fsc))]
    return float(np.clip(best[0], -800.0, 800.0)), float(np.clip(best[1], -800.0, 800.0))
