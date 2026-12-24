import numpy as np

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


def _scores(cands, x, y, t, ch, sig=1.0, n=_N, chunk=18):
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


def _merge(parts, radius, cap=12):
    out = []
    r2 = radius * radius
    for arr in parts:
        if arr is None or np.size(arr) == 0:
            continue
        for q in np.asarray(arr, float).reshape(-1, 2):
            if all((q[0] - z[0]) ** 2 + (q[1] - z[1]) ** 2 >= r2 for z in out):
                out.append(q.copy())
                if len(out) >= cap:
                    return np.asarray(out, float)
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


def _pattern(starts, x, y, t, ch, stages, chunk=18):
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


def _sub(x, y, t, ch, cap):
    E = t.size
    if E <= cap:
        return x, y, t, ch
    ii = np.linspace(0, E - 1, cap).astype(np.int64)
    return x[ii], y[ii], t[ii], ch[ii]


def estimate(x, y, t, p):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    t = np.asarray(t, float)
    p = np.asarray(p)
    if t.size < 16:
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

    xs, ys, ts, cs = _sub(x, y, t, ch, 3400)
    xb, yb, tb, cb = _sub(x, y, t, ch, 1500)

    vals = np.arange(-720.0, 721.0, 45.0)
    U, V = np.meshgrid(vals, vals, indexing='ij')
    grid = np.column_stack((U.ravel(), V.ravel()))

    sc1 = _scores(grid, xs, ys, ts, cs, sig=1.2, chunk=18)
    p1 = _pick(grid, sc1, 7, 58.0)
    sc2 = _scores(grid, xb, yb, tb, cb, sig=2.5, chunk=18)
    p2 = _pick(grid, sc2, 4, 105.0)

    fv = np.arange(-150.0, 151.0, 25.0)
    FU, FV = np.meshgrid(fv, fv, indexing='ij')
    fgrid = np.column_stack((FU.ravel(), FV.ravel()))
    scf = _scores(fgrid, xs, ys, ts, cs, sig=0.85, chunk=18)
    pslow = _pick(fgrid, scf, 3, 34.0)

    p3 = np.zeros((0, 2))
    centre = (x * x + y * y) < 22.0 * 22.0
    if int(centre.sum()) >= 120:
        xc, yc, tc2, cc = _sub(x[centre], y[centre], t[centre], ch[centre], 1400)
        vc = np.arange(-600.0, 601.0, 100.0)
        UC, VC = np.meshgrid(vc, vc, indexing='ij')
        cg = np.column_stack((UC.ravel(), VC.ravel()))
        sc3 = _scores(cg, xc, yc, tc2, cc, sig=1.5, chunk=18)
        p3 = _pick(cg, sc3, 2, 78.0)

    pq = []
    vq = np.arange(-600.0, 601.0, 150.0)
    QU, QV = np.meshgrid(vq, vq, indexing='ij')
    qgrid = np.column_stack((QU.ravel(), QV.ravel()))
    for mx, my in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        m = ((x * mx) >= 0.0) & ((y * my) >= 0.0)
        if int(m.sum()) >= 90:
            xq, yq, tq, cq = _sub(x[m], y[m], t[m], ch[m], 750)
            sq = _scores(qgrid, xq, yq, tq, cq, sig=1.5, chunk=18)
            pq.append(_pick(qgrid, sq, 1, 150.0))

    starts = _merge([base, p1, p2, pslow, p3] + pq, 12.0, cap=12)
    refined = _pattern(
        starts, xs, ys, ts, cs,
        [(1.20, (30.0, 15.0, 7.5, 3.75)),
         (1.00, (2.0, 1.0, 0.5, 0.25, 0.125))],
        chunk=18,
    )
    rsc = _scores(refined, xs, ys, ts, cs, sig=1.0, chunk=18)
    order = np.argsort(-rsc)
    top = refined[order[:5]]

    sharp = _pattern(
        top, xs, ys, ts, cs,
        [(0.85, (1.5, 0.75, 0.375, 0.1875))],
        chunk=18,
    )
    ssc = _scores(sharp, xs, ys, ts, cs, sig=0.85, chunk=18)
    sharp_top = sharp[np.argsort(-ssc)[:3]]

    pol1 = _pattern(
        top[:3], x, y, t, ch,
        [(1.00, (2.0, 1.0, 0.5, 0.25, 0.125))],
        chunk=14,
    )
    pol85 = _pattern(
        sharp_top, x, y, t, ch,
        [(0.85, (2.0, 1.0, 0.5, 0.25, 0.125))],
        chunk=14,
    )

    final = np.vstack([
        np.array([[0.0, 0.0], [ur, vr], [up, vp]], float),
        pol1, pol85, sharp_top, top,
        p1[:3], p2[:2], pslow[:2], p3[:1],
    ])
    final = np.clip(final, -800.0, 800.0)

    s1 = _scores(final, x, y, t, ch, sig=1.00, chunk=12)
    s85 = _scores(final, x, y, t, ch, sig=0.85, chunk=12)
    z1 = (s1 - s1.mean()) / (s1.std() + 1e-15)
    z85 = (s85 - s85.mean()) / (s85.std() + 1e-15)
    total = 0.65 * z1 + 0.35 * z85
    best = final[int(np.argmax(total))]
    return float(np.clip(best[0], -800.0, 800.0)), float(np.clip(best[1], -800.0, 800.0))
