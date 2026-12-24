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


def _scores(cands, x, y, t, ch, sig=1.0, n=_N, chunk=16):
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


def _exact_scores(cands, x, y, t, ch, n=_N, chunk=8):
    """Unsmooothed bilinear pixel-histogram variance, separately per polarity."""
    cands = np.asarray(cands, float).reshape(-1, 2)
    K = cands.shape[0]
    out = np.zeros(K)
    if K == 0 or t.size == 0:
        return out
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
        H = H.reshape(B, 2, NN)
        ss = np.sum(H * H, axis=(1, 2))
        cnt = np.sum(H, axis=2)
        out[s0:s1] = ss - np.sum(cnt * cnt, axis=1) / NN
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


def _merge(parts, radius, cap=30):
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


def _sub(x, y, t, ch, cap):
    E = t.size
    if E <= cap:
        return x, y, t, ch
    ii = np.linspace(0, E - 1, cap).astype(np.int64)
    return x[ii], y[ii], t[ii], ch[ii]


def _pattern_gauss(starts, x, y, t, ch, stages, chunk=14):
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


def _pattern_exact(starts, x, y, t, ch, steps, chunk=8):
    cur = np.clip(np.asarray(starts, float).reshape(-1, 2), -800.0, 800.0)
    K = cur.shape[0]
    if K == 0:
        return cur
    for step in steps:
        trial = cur[:, None, :] + _OFFS[None, :, :] * float(step)
        trial = np.clip(trial, -800.0, 800.0)
        flat = trial.reshape(-1, 2)
        sc = _exact_scores(flat, x, y, t, ch, chunk=chunk).reshape(K, 9)
        idx = np.argmax(sc, axis=1)
        cur = trial[np.arange(K), idx]
    return cur


def _plane_seed(x, y, t, p):
    tc = t - t.mean()
    d = tc @ tc + 1e-18
    u, v = (tc @ x) / d, (tc @ y) / d
    if t.size < 16:
        return float(u), float(v)
    Tm = np.abs(t).max() + 1e-9
    S = 8.0 / Tm
    tau = t * S
    pol = (p > 0).astype(np.int64)
    cs, G = 8.0, 14
    half = G * cs / 2.0
    nC = 2 * G * G
    for _ in range(2):
        X = x - u * t
        Y = y - v * t
        ix = np.floor((X + half) / cs).astype(np.int64)
        iy = np.floor((Y + half) / cs).astype(np.int64)
        ok = (ix >= 0) & (ix < G) & (iy >= 0) & (iy < G)
        if int(ok.sum()) < 32:
            break
        cell = ((ix * G + iy) * 2 + pol)[ok]
        Xo = X[ok] - (ix[ok] + 0.5) * cs + half
        Yo = Y[ok] - (iy[ok] + 0.5) * cs + half
        To = tau[ok]
        n = np.bincount(cell, minlength=nC).astype(float)
        bs = lambda w: np.bincount(cell, w, nC)
        sx, sy, st = bs(Xo), bs(Yo), bs(To)
        sxx, sxy, sxt = bs(Xo * Xo), bs(Xo * Yo), bs(Xo * To)
        syy, syt, stt = bs(Yo * Yo), bs(Yo * To), bs(To * To)
        sel = n >= 8
        if int(sel.sum()) < 2:
            break
        nn = n[sel]
        mx, my, mt = sx[sel] / nn, sy[sel] / nn, st[sel] / nn
        Cm = np.empty((nn.size, 3, 3))
        Cm[:, 0, 0] = sxx[sel] / nn - mx * mx
        Cm[:, 1, 1] = syy[sel] / nn - my * my
        Cm[:, 2, 2] = stt[sel] / nn - mt * mt
        Cm[:, 0, 1] = Cm[:, 1, 0] = sxy[sel] / nn - mx * my
        Cm[:, 0, 2] = Cm[:, 2, 0] = sxt[sel] / nn - mx * mt
        Cm[:, 1, 2] = Cm[:, 2, 1] = syt[sel] / nn - my * mt
        lam, vec = np.linalg.eigh(Cm)
        nv = vec[:, :, 0]
        q = (lam[:, 1] - lam[:, 0]) / (lam[:, 1] + 1e-12)
        W = nn * q * q
        a = nv[:, :2]
        c = nv[:, 2]
        A = (W[:, None, None] * a[:, :, None] * a[:, None, :]).sum(0)
        r = -S * ((W * c) @ a)
        A = A + (1e-9 * np.trace(A) + 1e-30) * np.eye(2)
        s = np.linalg.solve(A, r)
        nrm = np.hypot(s[0], s[1])
        s = s * min(1.0, 1000.0 / (nrm + 1e-12))
        u += s[0]
        v += s[1]
    return float(np.clip(u, -800.0, 800.0)), float(np.clip(v, -800.0, 800.0))


def estimate(x, y, t, p):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    t = np.asarray(t, float)
    p = np.asarray(p)
    if t.size < 16:
        return 0.0, 0.0
    x = np.clip(x, -32.0, 32.0)
    y = np.clip(y, -32.0, 32.0)
    ch = (p > 0).astype(np.int64)

    tc = t - t.mean()
    d = float(tc @ tc)
    if d < 1e-16:
        ur = vr = 0.0
    else:
        ur = float(np.clip((tc @ x) / d, -800.0, 800.0))
        vr = float(np.clip((tc @ y) / d, -800.0, 800.0))
    up, vp = _phase(x, y, t)
    upl, vpl = _plane_seed(x, y, t, p)
    base_c = np.array([[0.0, 0.0], [ur, vr], [up, vp], [upl, vpl]], float)

    xs, ys, ts, cs = _sub(x, y, t, ch, 3400)
    xb, yb, tb, cb = _sub(x, y, t, ch, 1300)
    xl, yl, tl, cl = _sub(x, y, t, ch, 2200)

    # Broad and sharp global lattices, retaining separated basins.
    vals = np.arange(-700.0, 701.0, 50.0)
    U, V = np.meshgrid(vals, vals, indexing='ij')
    grid = np.column_stack((U.ravel(), V.ravel()))
    sc1 = _scores(grid, xs, ys, ts, cs, sig=1.25, chunk=16)
    p1 = _pick(grid, sc1, 8, 50.0)

    vb = np.arange(-660.0, 661.0, 60.0)
    UB, VB = np.meshgrid(vb, vb, indexing='ij')
    bgrid = np.column_stack((UB.ravel(), VB.ravel()))
    sc2 = _scores(bgrid, xb, yb, tb, cb, sig=2.60, chunk=16)
    p2 = _pick(bgrid, sc2, 4, 105.0)

    fv = np.arange(-180.0, 181.0, 24.0)
    FU, FV = np.meshgrid(fv, fv, indexing='ij')
    fgrid = np.column_stack((FU.ravel(), FV.ravel()))
    scf = _scores(fgrid, xl, yl, tl, cl, sig=0.82, chunk=16)
    pslow = _pick(fgrid, scf, 3, 35.0)

    # Centre subpatch candidates for nearby-object / mixed motion.
    p3 = np.zeros((0, 2))
    p3f = np.zeros((0, 2))
    centre = (x * x + y * y) < 22.0 * 22.0
    if int(centre.sum()) >= 110:
        xc, yc, tc2, cc = _sub(x[centre], y[centre], t[centre], ch[centre], 1150)
        vc = np.arange(-600.0, 601.0, 100.0)
        UC, VC = np.meshgrid(vc, vc, indexing='ij')
        cg = np.column_stack((UC.ravel(), VC.ravel()))
        sc3 = _scores(cg, xc, yc, tc2, cc, sig=1.40, chunk=16)
        p3 = _pick(cg, sc3, 2, 78.0)

        xf, yf, tf, cf = _sub(x[centre], y[centre], t[centre], ch[centre], 800)
        mf = np.arange(-300.0, 301.0, 50.0)
        MC, NC = np.meshgrid(mf, mf, indexing='ij')
        mg = np.column_stack((MC.ravel(), NC.ravel()))
        sc4 = _scores(mg, xf, yf, tf, cf, sig=1.10, chunk=16)
        p3f = _pick(mg, sc4, 2, 58.0)

    pq = []
    vq = np.arange(-600.0, 601.0, 150.0)
    QU, QV = np.meshgrid(vq, vq, indexing='ij')
    qgrid = np.column_stack((QU.ravel(), QV.ravel()))
    for mx, my in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        m = ((x * mx) >= 0.0) & ((y * my) >= 0.0)
        if int(m.sum()) >= 70:
            xq, yq, tq, cq = _sub(x[m], y[m], t[m], ch[m], 650)
            sq = _scores(qgrid, xq, yq, tq, cq, sig=1.42, chunk=16)
            pq.append(_pick(qgrid, sq, 1, 140.0))

    starts = _merge([base_c, p1, p2, pslow, p3, p3f] + pq, 9.0, cap=16)

    refined = _pattern_gauss(
        starts, xs, ys, ts, cs,
        [(1.25, (32.0, 16.0, 8.0, 4.0)),
         (1.00, (2.0, 1.0, 0.5, 0.25, 0.125))],
        chunk=14,
    )
    rsc = _scores(refined, xs, ys, ts, cs, sig=1.00, chunk=12)
    top = refined[np.argsort(-rsc)[:4]]

    # Full-event broad polishing is always the robust fallback.
    polished = _pattern_gauss(
        top, x, y, t, ch,
        [(1.00, (8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.125))],
        chunk=10,
    )
    pb = _scores(polished, x, y, t, ch, sig=1.00, chunk=10)
    broad_best = polished[int(np.argmax(pb))]
    spd = float(np.hypot(broad_best[0], broad_best[1]))

    # Exact histogram refinement only where the broad optimum is slow/medium.
    w = float(np.clip((210.0 - spd) / 130.0, 0.0, 1.0))
    ex_full = np.zeros((0, 2))
    ex_sub_best = np.zeros((0, 2))
    if w > 0.05 and refined.shape[0] > 0:
        r0 = _exact_scores(refined, xs, ys, ts, cs, chunk=10)
        ex_start = refined[np.argsort(-r0)[:5]]
        ex_sub = _pattern_exact(
            ex_start, xs, ys, ts, cs,
            (2.0, 1.0, 0.5, 0.25, 0.125, 0.0625),
            chunk=10,
        )
        rex = _exact_scores(ex_sub, xs, ys, ts, cs, chunk=10)
        ex_top = ex_sub[np.argsort(-rex)[:3]]
        ex_sub_best = ex_top
        ex_full = _pattern_exact(
            ex_top, x, y, t, ch,
            (1.0, 0.5, 0.25, 0.125, 0.0625),
            chunk=8,
        )

    parts = [base_c, polished, top, refined[:4],
             p1[:3], p2[:2], pslow[:2], p3[:2], p3f[:2]] + pq
    if ex_full.size > 0:
        parts = [base_c, ex_full, polished, ex_sub_best] + parts[2:]
    final = _merge(parts, 1.0, cap=28)
    final = np.clip(final, -800.0, 800.0)

    s1 = _scores(final, x, y, t, ch, sig=1.00, chunk=8)
    if w > 0.01:
        se = _exact_scores(final, x, y, t, ch, chunk=7)
        s72 = _scores(final, x, y, t, ch, sig=0.72, chunk=8)
        z1 = (s1 - s1.mean()) / (s1.std() + 1e-15)
        ze = (se - se.mean()) / (se.std() + 1e-15)
        z7 = (s72 - s72.mean()) / (s72.std() + 1e-15)
        total = (1.0 - w) * z1 + w * (0.70 * ze + 0.30 * z7)
    else:
        total = s1

    best = final[int(np.argmax(total))]
    return float(np.clip(best[0], -800.0, 800.0)), float(np.clip(best[1], -800.0, 800.0))
