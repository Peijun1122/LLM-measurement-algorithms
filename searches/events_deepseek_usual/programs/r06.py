import numpy as np

_WC = {}
_CW = {}


def _weight(n, sig):
    key = (int(n), round(float(sig), 5))
    w = _WC.get(key)
    if w is None:
        fy = np.fft.fftfreq(n)[:, None]
        fx = np.fft.rfftfreq(n)[None, :]
        h = np.exp(-4.0 * np.pi * np.pi * sig * sig * (fy * fy + fx * fx))
        col = np.ones(n // 2 + 1)
        col[1:-1] = 2.0
        w = h * col[None, :]
        w[0, 0] = 0.0
        _WC[key] = w
    return w


def _corr_weight(n, sig):
    key = (int(n), round(float(sig), 5))
    w = _CW.get(key)
    if w is None:
        fy = np.fft.fftfreq(n)[:, None]
        fx = np.fft.rfftfreq(n)[None, :]
        w = np.exp(-4.0 * np.pi * np.pi * sig * sig * (fy * fy + fx * fx))
        w[0, 0] = 0.0
        _CW[key] = w
    return w


def _scores(cands, x, y, t, sig=1.0, n=88, R=44.0, chunk=9):
    cands = np.asarray(cands, float).reshape(-1, 2)
    K = cands.shape[0]
    out = np.zeros(K)
    if K == 0 or t.size == 0:
        return out
    W = _weight(n, sig)
    NN = n * n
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
        row = (np.arange(B, dtype=np.int64) * NN)[:, None]
        idx = (row + iy * n + ix)[ok]
        fx, fy = ax[ok], ay[ok]
        H = np.bincount(idx, (1.0 - fx) * (1.0 - fy), minlength=B * NN)
        H += np.bincount(idx + 1, fx * (1.0 - fy), minlength=B * NN)
        H += np.bincount(idx + n, (1.0 - fx) * fy, minlength=B * NN)
        H += np.bincount(idx + n + 1, fx * fy, minlength=B * NN)
        F = np.fft.rfft2(H.reshape(B, n, n), axes=(1, 2))
        F[:, 0, 0] = 0.0
        P = F.real * F.real + F.imag * F.imag
        out[s0:s1] = np.sum(P * W[None, :, :], axis=(1, 2))
    return out


def _slice_correlations(x, y, t, sig=1.6):
    n, R, NB = 128, 64.0, 14
    span = float(t.max() - t.min())
    if span <= 1e-9:
        return None
    b = ((t - t.min()) / span * NB).astype(np.int64)
    b = np.clip(b, 0, NB - 1)
    cnt = np.bincount(b, minlength=NB)
    tb = np.bincount(b, t, minlength=NB) / np.maximum(cnt, 1)
    NN = n * n
    X = x + R
    Y = y + R
    ix = np.floor(X).astype(np.int64)
    iy = np.floor(Y).astype(np.int64)
    fx = X - ix
    fy = Y - iy
    ok = (ix >= 0) & (ix < n - 1) & (iy >= 0) & (iy < n - 1)
    if not np.any(ok):
        return None
    row = (b[ok] * NN)
    idx = row + iy[ok] * n + ix[ok]
    fx, fy = fx[ok], fy[ok]
    H = np.bincount(idx, (1.0 - fx) * (1.0 - fy), minlength=NB * NN)
    H += np.bincount(idx + 1, fx * (1.0 - fy), minlength=NB * NN)
    H += np.bincount(idx + n, (1.0 - fx) * fy, minlength=NB * NN)
    H += np.bincount(idx + n + 1, fx * fy, minlength=NB * NN)
    F = np.fft.rfft2(H.reshape(NB, n, n), axes=(1, 2))
    return F, tb, cnt, n


def _global_candidates(x, y, t):
    lc = _slice_correlations(x, y, t, 1.6)
    if lc is None:
        return np.zeros((0, 2))
    F, tb, cnt, n = lc
    active = np.flatnonzero(cnt > 0)
    if active.size < 2:
        return np.zeros((0, 2))
    W = _corr_weight(n, 1.6)
    vals = np.arange(-800.0, 801.0, 25.0)
    U, V = np.meshgrid(vals, vals, indexing='ij')
    us, vs = U.ravel(), V.ravel()
    score = np.zeros(us.size)
    half = n / 2.0
    for ia in range(active.size):
        i = active[ia]
        for ja in range(ia + 1, active.size):
            j = active[ja]
            dt = float(tb[j] - tb[i])
            if dt <= 1e-7:
                continue
            corr = np.fft.irfft2(np.conj(F[i]) * F[j] * W, s=(n, n))
            corr = np.fft.fftshift(corr)
            px = half + us * dt
            py = half + vs * dt
            valid = (px > 1.0) & (px < n - 2.0) & (py > 1.0) & (py < n - 2.0)
            if not np.any(valid):
                continue
            x0 = np.floor(px[valid]).astype(np.int64)
            y0 = np.floor(py[valid]).astype(np.int64)
            ax = px[valid] - x0
            ay = py[valid] - y0
            val = ((1.0 - ax) * (1.0 - ay) * corr[y0, x0]
                   + ax * (1.0 - ay) * corr[y0, x0 + 1]
                   + (1.0 - ax) * ay * corr[y0 + 1, x0]
                   + ax * ay * corr[y0 + 1, x0 + 1])
            score[valid] += 2.0 * val
    return np.column_stack((us, vs)), score


def _pick(cands, scores, m, radius):
    order = np.argsort(-scores)
    out = []
    r2 = radius * radius
    for k in order:
        if not np.isfinite(scores[k]):
            continue
        c = cands[k]
        if all((c[0] - q[0]) ** 2 + (c[1] - q[1]) ** 2 >= r2 for q in out):
            out.append(np.array(c, float))
            if len(out) >= m:
                break
    return np.asarray(out, float) if out else np.zeros((0, 2))


def _pattern(start, x, y, t, steps, sig=1.0):
    cur = np.clip(np.asarray(start, float), -850.0, 850.0)
    offs = np.array([[-1, -1], [-1, 0], [-1, 1],
                     [0, -1], [0, 0], [0, 1],
                     [1, -1], [1, 0], [1, 1]], float)
    for step in steps:
        trial = np.clip(cur[None, :] + offs * step, -850.0, 850.0)
        sc = _scores(trial, x, y, t, sig=sig, chunk=9)
        cur = trial[int(np.argmax(sc))]
    return cur


def estimate(x, y, t, p):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    t = np.asarray(t, float)
    if t.size < 16:
        return 0.0, 0.0

    tc = t - t.mean()
    d = float(tc @ tc) + 1e-18
    ur = float(np.clip((tc @ x) / d, -850.0, 850.0))
    vr = float(np.clip((tc @ y) / d, -850.0, 850.0))

    gc = _global_candidates(x, y, t)
    if isinstance(gc, tuple):
        grid, sc = gc
        starts = _pick(grid, sc, 4, 70.0) if grid.size else np.zeros((0, 2))
    else:
        starts = np.zeros((0, 2))

    refined = []
    for c in starts:
        refined.append(_pattern(c, x, y, t, (25.0, 12.5, 6.25, 3.125, 1.5625), 1.0))
    if refined:
        final = np.vstack([np.asarray(refined, float),
                           np.array([[0.0, 0.0], [ur, vr]], float)])
    else:
        final = np.array([[0.0, 0.0], [ur, vr]], float)

    fs = _scores(final, x, y, t, sig=1.0, chunk=9)
    best = final[int(np.argmax(fs))]
    return float(best[0]), float(best[1])
