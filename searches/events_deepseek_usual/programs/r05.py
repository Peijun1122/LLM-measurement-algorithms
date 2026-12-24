import numpy as np
from scipy.spatial import cKDTree

_WC = {}


def _weight(n, sig):
    key = (int(n), round(float(sig), 4))
    w = _WC.get(key)
    if w is None:
        fy = np.fft.fftfreq(n)[:, None]
        fx = np.fft.rfftfreq(n)[None, :]
        h2 = np.exp(-4.0 * np.pi * np.pi * sig * sig * (fy * fy + fx * fx))
        col = np.ones(n // 2 + 1)
        col[1:-1] = 2.0
        w = h2 * col[None, :]
        w[0, 0] = 0.0
        _WC[key] = w
    return w


def _scores(cands, x, y, t, ew, sig, n, R, chunk=48):
    cands = np.asarray(cands, float).reshape(-1, 2)
    K = cands.shape[0]
    out = np.zeros(K)
    if K == 0 or t.size == 0:
        return out
    W = _weight(n, sig)
    NN = n * n
    xs = x[None, :]
    ys = y[None, :]
    ts = t[None, :]
    E = t.size
    for s in range(0, K, chunk):
        e = min(K, s + chunk)
        B = e - s
        cu = cands[s:e, 0][:, None]
        cv = cands[s:e, 1][:, None]
        X = xs - cu * ts + R
        Y = ys - cv * ts + R
        ix = np.floor(X).astype(np.int64)
        iy = np.floor(Y).astype(np.int64)
        fx = X - ix
        fy = Y - iy
        ok = (ix >= 0) & (ix < n - 1) & (iy >= 0) & (iy < n - 1)
        if not np.any(ok):
            continue
        row = (np.arange(B, dtype=np.int64) * NN)[:, None]
        idx = (row + iy * n + ix)[ok]
        ax = fx[ok]
        ay = fy[ok]
        ww = np.broadcast_to(ew[None, :], (B, E))[ok]
        H = np.bincount(idx, ww * (1.0 - ax) * (1.0 - ay), minlength=B * NN)
        H += np.bincount(idx + 1, ww * ax * (1.0 - ay), minlength=B * NN)
        H += np.bincount(idx + n, ww * (1.0 - ax) * ay, minlength=B * NN)
        H += np.bincount(idx + n + 1, ww * ax * ay, minlength=B * NN)
        F = np.fft.rfft2(H.reshape(B, n, n), axes=(1, 2))
        F[:, 0, 0] = 0.0
        P = F.real * F.real + F.imag * F.imag
        out[s:e] = np.sum(P * W[None, :, :], axis=(1, 2))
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
    dt = t[pos].mean() - t[neg].mean()
    if abs(dt) < 1e-9:
        return 0.0, 0.0
    u = i / dt
    v = j / dt
    r = np.hypot(u, v)
    if r > 850.0:
        u *= 850.0 / r
        v *= 850.0 / r
    return float(u), float(v)


def _deburst(x, y, t, p):
    n = t.size
    # Pixel cell is only used to find repeated threshold crossings at one sensor site.
    ix = np.clip(np.floor(x + 32.5).astype(np.int64), 0, 63)
    iy = np.clip(np.floor(y + 32.5).astype(np.int64), 0, 63)
    key = ((ix * 64 + iy) << 1) + (p > 0).astype(np.int64)
    order = np.lexsort((t, key))
    ks = key[order]
    ts = t[order]
    head = np.empty(n, dtype=bool)
    head[0] = True
    if n > 1:
        head[1:] = (ks[1:] != ks[:-1]) | ((ts[1:] - ts[:-1]) > 1.6e-3)
    gid = np.cumsum(head) - 1
    ng = int(gid[-1]) + 1
    cnt = np.bincount(gid, minlength=ng).astype(float)
    # The leading event represents the physical threshold crossing; trailing
    # events belong to its response tail. Preserve the passage's event mass.
    first_pos = np.flatnonzero(head)
    sel = order[first_pos]
    w = np.minimum(cnt, 6.0)
    return x[sel], y[sel], t[sel], w


def _denoise(gx, gy, gt, gw):
    ng = gt.size
    if ng < 80:
        return gx, gy, gt, gw
    # Normalize coordinates to an approximate neighbourhood of 2.5 px / 1.6 ms.
    coords = np.column_stack((gx / 2.5, gy / 2.5, gt / 1.6e-3))
    tree = cKDTree(coords)
    counts = tree.query_ball_point(coords, 1.0, return_length=True)
    keep = counts >= 2
    if keep.sum() < max(20, int(0.25 * ng)):
        keep = np.ones(ng, dtype=bool)
    return gx[keep], gy[keep], gt[keep], gw[keep]


def _regression(x, y, t, w):
    sw = float(np.sum(w)) + 1e-30
    mt = float(np.sum(w * t)) / sw
    tc = t - mt
    d = float(np.sum(w * tc * tc))
    if d < 1e-16:
        return 0.0, 0.0
    u = float(np.sum(w * tc * x) / d)
    v = float(np.sum(w * tc * y) / d)
    r = np.hypot(u, v)
    if r > 850.0:
        u *= 850.0 / r
        v *= 850.0 / r
    return u, v


def _refine(starts, x, y, t, w):
    cur = np.clip(np.asarray(starts, float), -850.0, 850.0)
    K = cur.shape[0]
    offs = np.array([
        [-1, -1], [-1, 0], [-1, 1],
        [0, -1], [0, 0], [0, 1],
        [1, -1], [1, 0], [1, 1]
    ], float)
    n, R = 100, 50.0
    stages = [
        (2.2, (64.0, 32.0, 16.0)),
        (1.3, (8.0, 4.0, 2.0)),
        (1.0, (1.0, 0.5)),
    ]
    for sig, steps in stages:
        for step in steps:
            trial = cur[:, None, :] + offs[None, :, :] * step
            flat = np.clip(trial.reshape(-1, 2), -850.0, 850.0)
            sc = _scores(flat, x, y, t, w, sig, n, R, chunk=48)
            sc = sc.reshape(K, 9)
            idx = np.argmax(sc, axis=1)
            cur = trial[np.arange(K), idx]
            cur = np.clip(cur, -850.0, 850.0)
    return cur


def estimate(x, y, t, p):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    t = np.asarray(t, float)
    p = np.asarray(p)
    if t.size < 16:
        return 0.0, 0.0

    gx, gy, gt, gw = _deburst(x, y, t, p)
    gx, gy, gt, gw = _denoise(gx, gy, gt, gw)
    if gt.size < 12:
        gx, gy, gt, gw = _deburst(x, y, t, p)

    ur, vr = _regression(gx, gy, gt, gw)
    up, vp = _phase(x, y, t)

    vals = np.arange(-720.0, 721.0, 120.0)
    U, V = np.meshgrid(vals, vals, indexing='ij')
    grid = np.column_stack([U.ravel(), V.ravel()])
    # Half-resolution spatial domain gives a broad, cheap first search.
    gscore = _scores(grid, 0.5 * gx, 0.5 * gy, 0.5 * gt, gw,
                     2.0, 56, 28.0, chunk=48)
    coarse = _pick(grid, gscore, 4, 140.0)

    extra = np.array([[0.0, 0.0], [ur, vr], [up, vp]], float)
    raw_starts = np.vstack([coarse, extra]) if coarse.size else extra
    starts = []
    for c in raw_starts:
        if all((c[0] - q[0]) ** 2 + (c[1] - q[1]) ** 2 >= 35.0 ** 2
               for q in starts):
            starts.append(c)
    starts = np.asarray(starts, float)

    refined = _refine(starts, gx, gy, gt, gw)
    final = np.vstack([refined, np.array([[0.0, 0.0], [ur, vr]], float)])
    fsc = _scores(final, gx, gy, gt, gw, 1.0, 100, 50.0, chunk=24)
    best = final[int(np.argmax(fsc))]
    return float(best[0]), float(best[1])
