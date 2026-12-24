import numpy as np

_N = 64
_NPAD = 66
_WC = {}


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


def _scores(cands, x, y, t, sig, chunk=32):
    cands = np.asarray(cands, float).reshape(-1, 2)
    K = cands.shape[0]
    out = np.zeros(K)
    if K == 0 or t.size == 0:
        return out

    W = _weight(_N, sig)
    n, npad, nn = _N, _NPAD, _N * _N
    npp = npad * npad
    xs = x[None, :]
    ys = y[None, :]
    ts = t[None, :]
    E = t.size

    for s0 in range(0, K, chunk):
        s1 = min(K, s0 + chunk)
        B = s1 - s0
        cu = cands[s0:s1, 0][:, None]
        cv = cands[s0:s1, 1][:, None]

        Xc = xs - cu * ts + 32.0
        Yc = ys - cv * ts + 32.0
        inside = (Xc >= 0.0) & (Xc < float(n)) & (Yc >= 0.0) & (Yc < float(n))
        if not np.any(inside):
            continue

        Xp = Xc + 1.0
        Yp = Yc + 1.0
        ix = np.floor(Xp).astype(np.int64)
        iy = np.floor(Yp).astype(np.int64)

        bb, ee = np.nonzero(inside)
        ixv = ix[bb, ee]
        iyv = iy[bb, ee]
        fxv = Xp[bb, ee] - ixv
        fyv = Yp[bb, ee] - iyv

        row = bb.astype(np.int64) * npp
        base = row + iyv * npad + ixv
        H = np.bincount(base, (1.0 - fxv) * (1.0 - fyv), minlength=B * npp)
        H += np.bincount(base + 1, fxv * (1.0 - fyv), minlength=B * npp)
        H += np.bincount(base + npad, (1.0 - fxv) * fyv, minlength=B * npp)
        H += np.bincount(base + npad + 1, fxv * fyv, minlength=B * npp)

        I = H.reshape(B, npad, npad)[:, 1:n + 1, 1:n + 1]
        F = np.fft.rfft2(I, axes=(1, 2))
        F[:, 0, 0] = 0.0
        P = F.real * F.real + F.imag * F.imag
        out[s0:s1] = np.sum(P * W[None, :, :], axis=(1, 2))
    return out


def _pick(cands, scores, m, radius):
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


def _phase(x, y, t):
    if t.size < 16:
        return 0.0, 0.0
    neg = t < 0
    pos = t >= 0
    if not np.any(neg) or not np.any(pos):
        return 0.0, 0.0
    win = np.outer(np.hanning(64), np.hanning(64))
    hist = lambda m: np.histogram2d(
        y[m], x[m], bins=64, range=[[-32.0, 32.0], [-32.0, 32.0]]
    )[0] * win
    A = hist(neg)
    B = hist(pos)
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


def _pattern(starts, x, y, t, stages):
    cur = np.clip(np.asarray(starts, float), -850.0, 850.0)
    K = cur.shape[0]
    offs = np.array([
        [-1, -1], [-1, 0], [-1, 1],
        [0, -1], [0, 0], [0, 1],
        [1, -1], [1, 0], [1, 1]
    ], float)
    for sig, steps in stages:
        for step in steps:
            trial = cur[:, None, :] + offs[None, :, :] * float(step)
            flat = np.clip(trial.reshape(-1, 2), -850.0, 850.0)
            sc = _scores(flat, x, y, t, sig, chunk=32).reshape(K, 9)
            idx = np.argmax(sc, axis=1)
            cur = trial[np.arange(K), idx]
            cur = np.clip(cur, -850.0, 850.0)
    return cur


def estimate(x, y, t, p):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    t = np.asarray(t, float)
    if t.size < 16:
        return 0.0, 0.0

    tc = t - t.mean()
    d = float(tc @ tc)
    if d < 1e-16:
        ur = vr = 0.0
    else:
        ur = float(np.clip((tc @ x) / d, -850.0, 850.0))
        vr = float(np.clip((tc @ y) / d, -850.0, 850.0))
    up, vp = _phase(x, y, t)

    # Deterministic time-balanced subsample for the global search.
    if t.size > 4096:
        idxs = np.linspace(0, t.size - 1, 4096).astype(np.int64)
        xs, ys, ts = x[idxs], y[idxs], t[idxs]
    else:
        xs, ys, ts = x, y, t

    vals = np.arange(-700.0, 701.0, 100.0)
    U, V = np.meshgrid(vals, vals, indexing='ij')
    grid = np.column_stack((U.ravel(), V.ravel()))
    base = np.array([[0.0, 0.0], [ur, vr], [up, vp]], float)
    cands = np.vstack([grid, base])

    sc = _scores(cands, xs, ys, ts, 3.5, chunk=40)
    picked = _pick(cands, sc, 6, 150.0)
    starts = np.vstack([picked, base]) if picked.size else base

    stages = [
        (3.5, (50.0, 25.0)),
        (2.2, (25.0, 12.5, 6.25)),
        (1.4, (6.25, 3.125, 1.5625)),
        (1.0, (1.5625, 0.78125, 0.390625)),
    ]
    refined = _pattern(starts, xs, ys, ts, stages)
    rsc = _scores(refined, xs, ys, ts, 1.0, chunk=24)
    order = np.argsort(-rsc)[:4]
    top = refined[order]

    # Full-event polishing and selection on the exact fixed-frame objective.
    polished = _pattern(top, x, y, t, [
        (1.0, (1.0, 0.5, 0.25, 0.125)),
    ])
    final = np.vstack([polished, top, base])
    fsc = _scores(final, x, y, t, 1.0, chunk=16)
    best = final[int(np.argmax(fsc))]
    return float(best[0]), float(best[1])
