import numpy as np

_N = 112
_R = 56.0
_SW = 0.35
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


def _scores(cands, x, y, t, pol, sig=1.0, n=_N, chunk=12):
    """Polarity-separated contrast plus signed-polarity coherence."""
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
    ch = pol.astype(np.int64)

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
        ixv, iyv = ix[bb, ee], iy[bb, ee]
        fx, fy = ax[bb, ee], ay[bb, ee]
        base = (bb.astype(np.int64) * BNN + ch[ee] * NN
                + iyv * n + ixv)

        H = np.bincount(base, (1.0 - fx) * (1.0 - fy), B * BNN)
        H += np.bincount(base + 1, fx * (1.0 - fy), B * BNN)
        H += np.bincount(base + n, (1.0 - fx) * fy, B * BNN)
        H += np.bincount(base + n + 1, fx * fy, B * BNN)

        F = np.fft.rfft2(H.reshape(B, 2, n, n), axes=(2, 3))
        F[:, :, 0, 0] = 0.0
        P0 = F[:, 0]
        P1 = F[:, 1]

        A = P0.real * P0.real + P0.imag * P0.imag
        Bp = P1.real * P1.real + P1.imag * P1.imag
        sep = A + Bp
        cross = P0.real * P1.real + P0.imag * P1.imag
        signed = sep - 2.0 * cross
        obj = sep + _SW * signed

        out[s0:s1] = np.sum(obj * W[None, None, :, :], axis=(1, 2, 3))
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


def _merge(base, extra, radius):
    out = [z.copy() for z in np.asarray(base, float).reshape(-1, 2)]
    if extra is not None and extra.size:
        for q in np.asarray(extra, float).reshape(-1, 2):
            if all((q[0] - z[0]) ** 2 + (q[1] - z[1]) ** 2 >= radius * radius
                   for z in out):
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
    if r > 850.0:
        u *= 850.0 / r
        v *= 850.0 / r
    return float(u), float(v)


def _pattern(starts, x, y, t, pol, stages, n=_N, chunk=12):
    cur = np.clip(np.asarray(starts, float).reshape(-1, 2), -850.0, 850.0)
    K = cur.shape[0]
    for sig, steps in stages:
        for step in steps:
            trial = cur[:, None, :] + _OFFS[None, :, :] * float(step)
            trial = np.clip(trial, -850.0, 850.0)
            flat = trial.reshape(-1, 2)
            sc = _scores(flat, x, y, t, pol, sig=sig, n=n,
                         chunk=chunk).reshape(K, 9)
            idx = np.argmax(sc, axis=1)
            cur = trial[np.arange(K), idx]
    return cur


def estimate(x, y, t, p):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    t = np.asarray(t, float)
    p = np.asarray(p)
    if t.size < 16:
        return 0.0, 0.0

    pol = (p > 0).astype(np.int64)
    tc = t - t.mean()
    d = float(tc @ tc)
    if d < 1e-16:
        ur = vr = 0.0
    else:
        ur = float(np.clip((tc @ x) / d, -850.0, 850.0))
        vr = float(np.clip((tc @ y) / d, -850.0, 850.0))
    up, vp = _phase(x, y, t)
    base = np.array([[0.0, 0.0], [ur, vr], [up, vp]], float)

    # Event-count adaptive final sharpness: noisy sparse patches need more smoothing.
    sig_final = 0.70 if t.size >= 3000 else (0.82 if t.size >= 1200 else 1.0)

    # Time-stratified subsample for the broad search.
    if t.size > 2800:
        ii = np.linspace(0, t.size - 1, 2800).astype(np.int64)
        xs, ys, ts, ps = x[ii], y[ii], t[ii], pol[ii]
    else:
        xs, ys, ts, ps = x, y, t, pol

    vals = np.arange(-720.0, 721.0, 60.0)
    U, V = np.meshgrid(vals, vals, indexing='ij')
    grid = np.column_stack((U.ravel(), V.ravel()))
    allc = np.vstack([grid, base])

    sc = _scores(allc, xs, ys, ts, ps, sig=3.0, chunk=12)
    picked = _pick(allc, sc, 7, 125.0)
    starts = _merge(picked, base, 22.0)
    if starts.shape[0] > 9:
        starts = starts[:9]

    stages = [
        (3.0, (45.0, 22.5)),
        (1.75, (20.0, 10.0, 5.0)),
        (1.10, (4.0, 2.0, 1.0)),
        (0.78, (1.0, 0.5, 0.25)),
    ]
    refined = _pattern(starts, xs, ys, ts, ps, stages, chunk=12)

    rsc = _scores(refined, xs, ys, ts, ps, sig=0.9, chunk=12)
    order = np.argsort(-rsc)
    top = refined[order[:4]]

    # Full-event polishing at the adaptive sharpness scale.
    polished = _pattern(top, x, y, t, pol,
                        [(sig_final, (0.5, 0.25, 0.125, 0.0625))],
                        chunk=10)

    final = np.vstack([polished, top[:2], base])
    sc_s = _scores(final, x, y, t, pol, sig=max(0.68, sig_final), chunk=10)
    sc_l = _scores(final, x, y, t, pol, sig=1.15, chunk=10)
    ns = float(np.max(sc_s)) + 1e-30
    nl = float(np.max(sc_l)) + 1e-30
    combined = 0.68 * sc_s / ns + 0.32 * sc_l / nl
    ans = final[int(np.argmax(combined))]
    return float(ans[0]), float(ans[1])
