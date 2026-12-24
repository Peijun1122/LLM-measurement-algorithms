import numpy as np

_N = 128
_R = 64.0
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


def _scores(cands, x, y, t, ch, sig=1.0, n=_N, chunk=24):
    """Summed Gaussian-smoothed image energy of the two polarity channels."""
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


def _pattern(starts, x, y, t, ch, stages, chunk=24):
    cur = np.clip(np.asarray(starts, float).reshape(-1, 2), -800.0, 800.0)
    K = cur.shape[0]
    if K == 0:
        return cur
    for sig, steps in stages:
        for step in steps:
            trial = cur[:, None, :] + _OFFS[None, :, :] * float(step)
            trial = np.clip(trial, -800.0, 800.0)
            flat = trial.reshape(-1, 2)
            sc = _scores(flat, x, y, t, ch, sig=sig, chunk=chunk).reshape(K, 9)
            idx = np.argmax(sc, axis=1)
            cur = trial[np.arange(K), idx]
    return cur


def estimate(x, y, t, p):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    t = np.asarray(t, float)
    p = np.asarray(p)
    E = t.size
    if E < 16:
        return 0.0, 0.0
    ch = (p > 0).astype(np.int64)

    tc = t - t.mean()
    d = float(tc @ tc)
    if d < 1e-16:
        ur = vr = 0.0
    else:
        ur = float(np.clip((tc @ x) / d, -800.0, 800.0))
        vr = float(np.clip((tc @ y) / d, -800.0, 800.0))
    up, vp = _phase(x, y, t)
    base = np.array([[0.0, 0.0], [ur, vr], [up, vp]], float)

    vals = np.arange(-720.0, 721.0, 45.0)
    U, V = np.meshgrid(vals, vals, indexing='ij')
    grid = np.column_stack((U.ravel(), V.ravel()))
    allc = np.vstack([grid, base])

    if E > 4200:
        ii = np.linspace(0, E - 1, 4200).astype(np.int64)
        xs, ys, ts, cs = x[ii], y[ii], t[ii], ch[ii]
    else:
        xs, ys, ts, cs = x, y, t, ch

    if E > 1600:
        jj = np.linspace(0, E - 1, 1600).astype(np.int64)
        xb, yb, tb, cb = x[jj], y[jj], t[jj], ch[jj]
    else:
        xb, yb, tb, cb = x, y, t, ch

    sc1 = _scores(allc, xs, ys, ts, cs, sig=1.2, chunk=24)
    p1 = _pick(allc, sc1, 7, 58.0)
    sc2 = _scores(allc, xb, yb, tb, cb, sig=2.5, chunk=24)
    p2 = _pick(allc, sc2, 4, 105.0)

    # Independent candidate source for mixed motion: centre subwindow.
    p3 = np.zeros((0, 2))
    centre = (x * x + y * y) < 22.0 * 22.0
    if int(centre.sum()) >= 120:
        xc, yc, tc2, cc = x[centre], y[centre], t[centre], ch[centre]
        if tc2.size > 1500:
            kk = np.linspace(0, tc2.size - 1, 1500).astype(np.int64)
            xc, yc, tc2, cc = xc[kk], yc[kk], tc2[kk], cc[kk]
        vc = np.arange(-600.0, 601.0, 100.0)
        UC, VC = np.meshgrid(vc, vc, indexing='ij')
        cg = np.column_stack((UC.ravel(), VC.ravel()))
        cg = np.vstack([cg, base])
        sc3 = _scores(cg, xc, yc, tc2, cc, sig=1.5, chunk=20)
        p3 = _pick(cg, sc3, 3, 78.0)

    starts = _merge([base, p1, p2, p3], 12.0)
    if starts.shape[0] > 13:
        starts = starts[:13]

    refined = _pattern(
        starts, xs, ys, ts, cs,
        [(1.20, (32.0, 16.0, 8.0, 4.0, 2.0)),
         (1.00, (1.0, 0.5, 0.25, 0.125))],
        chunk=24,
    )
    rsc = _scores(refined, xs, ys, ts, cs, sig=1.0, chunk=20)
    order = np.argsort(-rsc)
    top = refined[order[:5]]

    # Full-event refinement with coarse enough first steps to remove subset bias.
    polished = _pattern(
        top, x, y, t, ch,
        [(1.00, (8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.125, 0.0625))],
        chunk=16,
    )

    final = np.vstack([polished, top, p1[:3], p2[:2], p3[:2], base])
    fsc = _scores(final, x, y, t, ch, sig=1.0, chunk=16)
    zsc = _scores(np.array([[0.0, 0.0]]), x, y, t, ch, sig=1.0, chunk=1)[0]
    if float(np.max(fsc)) < float(zsc):
        return 0.0, 0.0
    best = final[int(np.argmax(fsc))]
    return float(np.clip(best[0], -800.0, 800.0)), float(np.clip(best[1], -800.0, 800.0))
