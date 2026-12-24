import numpy as np

_N, _R, _SIG = 88, 44.0, 1.0
_WC = {}
_KC = {}

def _weight(n, sig):
    key = (int(n), round(float(sig), 5))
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

def _kernels(n, sig):
    key = (int(n), round(float(sig), 5))
    z = _KC.get(key)
    if z is None:
        fy = np.fft.fftfreq(n)[:, None]
        fx = np.fft.rfftfreq(n)[None, :]
        kx = 2.0 * np.pi * fx
        ky = 2.0 * np.pi * fy
        G = np.exp(-2.0 * np.pi * np.pi * sig * sig * (fy * fy + fx * fx))
        Wx = G * (1j * kx)
        Wy = G * (1j * ky)
        Wxx = G * (-(kx * kx))
        Wxy = G * (-(kx * ky))
        Wyy = G * (-(ky * ky))
        z = (G, Wx, Wy, Wxx, Wxy, Wyy)
        _KC[key] = z
    return z

def _scores(cands, x, y, t, sig=1.0, n=_N, R=_R, chunk=24):
    cands = np.asarray(cands, float).reshape(-1, 2)
    K = cands.shape[0]
    out = np.zeros(K)
    if K == 0 or t.size == 0:
        return out
    W = _weight(n, sig)
    nn = n * n
    xs, ys, ts = x[None, :], y[None, :], t[None, :]
    for s in range(0, K, chunk):
        e = min(K, s + chunk)
        B = e - s
        X = xs - cands[s:e, 0][:, None] * ts + R
        Y = ys - cands[s:e, 1][:, None] * ts + R
        ix = np.floor(X).astype(np.int64)
        iy = np.floor(Y).astype(np.int64)
        ax = X - ix
        ay = Y - iy
        ok = (ix >= 0) & (ix < n - 1) & (iy >= 0) & (iy < n - 1)
        if not np.any(ok):
            continue
        row = (np.arange(B, dtype=np.int64) * nn)[:, None]
        idx = (row + iy * n + ix)[ok]
        fx = ax[ok]
        fy = ay[ok]
        H = np.bincount(idx, (1.0 - fx) * (1.0 - fy), minlength=B * nn)
        H += np.bincount(idx + 1, fx * (1.0 - fy), minlength=B * nn)
        H += np.bincount(idx + n, (1.0 - fx) * fy, minlength=B * nn)
        H += np.bincount(idx + n + 1, fx * fy, minlength=B * nn)
        F = np.fft.rfft2(H.reshape(B, n, n), axes=(1, 2))
        F[:, 0, 0] = 0.0
        P = F.real * F.real + F.imag * F.imag
        out[s:e] = np.sum(P * W[None, :, :], axis=(1, 2))
    return out

def _moments(x, y, t, u, v, n=_N, R=_R, sig=_SIG):
    X = x - u * t + R
    Y = y - v * t + R
    ix = np.floor(X).astype(np.int64)
    iy = np.floor(Y).astype(np.int64)
    fx = X - ix
    fy = Y - iy
    ok = (ix >= 0) & (ix < n - 1) & (iy >= 0) & (iy < n - 1)
    if not np.any(ok):
        return 0.0, 0.0, -1.0, 0.0, -1.0, 0.0
    nn = n * n
    idx = (iy * n + ix)[ok]
    ax, ay = fx[ok], fy[ok]
    w00 = (1.0 - ax) * (1.0 - ay)
    w10 = ax * (1.0 - ay)
    w01 = (1.0 - ax) * ay
    w11 = ax * ay
    tt = t[ok]
    layers = []
    for ww in (np.ones_like(tt), tt, tt * tt):
        H = (np.bincount(idx, ww * w00, nn) + np.bincount(idx + 1, ww * w10, nn)
             + np.bincount(idx + n, ww * w01, nn) + np.bincount(idx + n + 1, ww * w11, nn))
        layers.append(H.reshape(n, n))
    F0 = np.fft.rfft2(layers[0])
    F1 = np.fft.rfft2(layers[1])
    F2 = np.fft.rfft2(layers[2])
    G, Wx, Wy, Wxx, Wxy, Wyy = _kernels(n, sig)
    J0 = np.fft.irfft2(F0 * G, s=(n, n))
    J1x = np.fft.irfft2(F1 * Wx, s=(n, n))
    J1y = np.fft.irfft2(F1 * Wy, s=(n, n))
    J2xx = np.fft.irfft2(F2 * Wxx, s=(n, n))
    J2xy = np.fft.irfft2(F2 * Wxy, s=(n, n))
    J2yy = np.fft.irfft2(F2 * Wyy, s=(n, n))
    score = float(np.sum(J0 * J0))
    gu = 2.0 * float(np.sum(J0 * J1x))
    gv = 2.0 * float(np.sum(J0 * J1y))
    Huu = 2.0 * float(np.sum(J1x * J1x + J0 * J2xx))
    Huv = 2.0 * float(np.sum(J1x * J1y + J0 * J2xy))
    Hvv = 2.0 * float(np.sum(J1y * J1y + J0 * J2yy))
    return gu, gv, Huu, Huv, Hvv, score

def _optimize(x, y, t, u, v, Tm):
    u = float(np.clip(u, -850.0, 850.0))
    v = float(np.clip(v, -850.0, 850.0))
    cap = 1.2 / max(Tm, 1e-6)
    for _ in range(6):
        gu, gv, Huu, Huv, Hvv, score = _moments(x, y, t, u, v)
        H = np.array([[Huu, Huv], [Huv, Hvv]], float)
        lam, V = np.linalg.eigh(H)
        mx = max(float(np.max(np.abs(lam))), 1e-30)
        floor = max(1e-9 * mx, 1e-30)
        lam = np.where(lam < -floor, lam, -np.maximum(floor, 0.02 * mx))
        g = np.array([gu, gv], float)
        step = -(V @ ((V.T @ g) / lam))
        nrm = float(np.hypot(step[0], step[1]))
        if not np.isfinite(nrm) or nrm < 1e-3:
            break
        if nrm > cap:
            step *= cap / nrm
        accepted = False
        for _bt in range(5):
            un = float(np.clip(u + step[0], -850.0, 850.0))
            vn = float(np.clip(v + step[1], -850.0, 850.0))
            sc = float(_scores(np.array([[un, vn]]), x, y, t, chunk=1)[0])
            if sc >= score - 1e-8 * abs(score) - 1e-9:
                u, v = un, vn
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
    return u, v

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
    return np.asarray(out, float) if out else cands[:1].copy()

def _phase(x, y, t):
    if t.size < 16:
        return 0.0, 0.0
    neg, pos = t < 0, t >= 0
    if not np.any(neg) or not np.any(pos):
        return 0.0, 0.0
    win = np.outer(np.hanning(64), np.hanning(64))
    hist = lambda m: np.histogram2d(y[m], x[m], bins=64, range=[[-32.0, 32.0], [-32.0, 32.0]])[0] * win
    A, B = hist(neg), hist(pos)
    F = np.fft.fft2(B) * np.conj(np.fft.fft2(A))
    C = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
    j, i = np.unravel_index(C.argmax(), C.shape)
    j, i = (j + 32) % 64 - 32, (i + 32) % 64 - 32
    dt = t[pos].mean() - t[neg].mean()
    if abs(dt) < 1e-9:
        return 0.0, 0.0
    u, v = i / dt, j / dt
    r = np.hypot(u, v)
    if r > 850.0:
        u *= 850.0 / r
        v *= 850.0 / r
    return float(u), float(v)

def _hough_candidates(x, y, t, p, u0, v0, Tm):
    if t.size < 24:
        return np.zeros((0, 2))
    X = x - u0 * t
    Y = y - v0 * t
    G, cs = 16, 6.0
    half = 0.5 * G * cs
    ix = np.floor((X + half) / cs).astype(np.int64)
    iy = np.floor((Y + half) / cs).astype(np.int64)
    ok = (ix >= 0) & (ix < G) & (iy >= 0) & (iy < G)
    if ok.sum() < 16:
        return np.zeros((0, 2))
    pol = (p > 0).astype(np.int64)
    cell = ((ix * G + iy) * 2 + pol)[ok]
    Xo = X[ok] - ((ix[ok] + 0.5) * cs - half)
    Yo = Y[ok] - ((iy[ok] + 0.5) * cs - half)
    S = 8.0 / max(Tm, 1e-6)
    To = S * t[ok]
    nC = 2 * G * G
    n = np.bincount(cell, minlength=nC).astype(float)
    bs = lambda w: np.bincount(cell, w, nC)
    sx, sy, st = bs(Xo), bs(Yo), bs(To)
    sxx, syy, stt = bs(Xo * Xo), bs(Yo * Yo), bs(To * To)
    sxy, sxt, syt = bs(Xo * Yo), bs(Xo * To), bs(Yo * To)
    sel = n >= 8
    if sel.sum() < 3:
        return np.zeros((0, 2))
    nn = n[sel]
    mx, my, mt = sx[sel] / nn, sy[sel] / nn, st[sel] / nn
    Cm = np.empty((nn.size, 3, 3), float)
    Cm[:, 0, 0] = sxx[sel] / nn - mx * mx
    Cm[:, 1, 1] = syy[sel] / nn - my * my
    Cm[:, 2, 2] = stt[sel] / nn - mt * mt
    Cm[:, 0, 1] = Cm[:, 1, 0] = sxy[sel] / nn - mx * my
    Cm[:, 0, 2] = Cm[:, 2, 0] = sxt[sel] / nn - mx * mt
    Cm[:, 1, 2] = Cm[:, 2, 1] = syt[sel] / nn - my * mt
    lam, vec = np.linalg.eigh(Cm)
    nv = vec[:, :, 0]
    q = (lam[:, 1] - lam[:, 0]) / (lam[:, 1] + 1e-12)
    a = nv[:, :2]
    c = -S * nv[:, 2]
    an2 = np.sum(a * a, axis=1)
    W = nn * q * q * an2
    good = W > (1e-10 * max(float(W.max()), 1e-30))
    if good.sum() < 3:
        return np.zeros((0, 2))
    a, c, W = a[good], c[good], W[good]

    out = []
    A = np.array([[np.sum(W * a[:, 0] * a[:, 0]), np.sum(W * a[:, 0] * a[:, 1])],
                  [np.sum(W * a[:, 0] * a[:, 1]), np.sum(W * a[:, 1] * a[:, 1])]])
    r = np.array([np.sum(W * a[:, 0] * c), np.sum(W * a[:, 1] * c)])
    A += (1e-8 * np.trace(A) + 1e-30) * np.eye(2)
    try:
        s = np.linalg.solve(A, r)
        out.append((u0 + s[0], v0 + s[1]))
    except Exception:
        pass

    vals = np.arange(-500.0, 501.0, 25.0)
    U, V = np.meshgrid(vals, vals, indexing='ij')
    wr = np.column_stack([U.ravel(), V.ravel()])
    res = wr @ a.T - c[None, :]
    sc = (np.exp(-0.5 * (res / 70.0) ** 2) @ W)
    order = np.argsort(-sc)
    picked = []
    for i in order:
        w = wr[i]
        if all((w[0] - q[0]) ** 2 + (w[1] - q[1]) ** 2 >= 110.0 ** 2 for q in picked):
            picked.append(w)
            out.append((u0 + w[0], v0 + w[1]))
            if len(picked) >= 6:
                break
    if not out:
        return np.zeros((0, 2))
    return np.clip(np.asarray(out, float), -850.0, 850.0)

def _pattern(x, y, t, u, v):
    cur = np.array([u, v], float)
    offs = np.array([[-1, -1], [-1, 0], [-1, 1],
                     [0, -1], [0, 0], [0, 1],
                     [1, -1], [1, 0], [1, 1]], float)
    for step in (8.0, 4.0, 2.0, 1.0, 0.5):
        trial = np.clip(cur[None, :] + offs * step, -850.0, 850.0)
        sc = _scores(trial, x, y, t, chunk=9)
        cur = trial[int(np.argmax(sc))]
    return float(cur[0]), float(cur[1])

def estimate(x, y, t, p):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    t = np.asarray(t, float)
    p = np.asarray(p)
    if t.size < 16:
        return 0.0, 0.0
    Tm = max(float(np.abs(t).max()), 1e-6)
    tc = t - t.mean()
    d = float(tc @ tc)
    if d < 1e-14:
        u0 = v0 = 0.0
    else:
        u0 = float(np.clip((tc @ x) / d, -850.0, 850.0))
        v0 = float(np.clip((tc @ y) / d, -850.0, 850.0))
    up, vp = _phase(x, y, t)
    hc = _hough_candidates(x, y, t, p, u0, v0, Tm)

    vals = np.arange(-700.0, 701.0, 50.0)
    U, V = np.meshgrid(vals, vals, indexing='ij')
    grid = np.column_stack([U.ravel(), V.ravel()])
    base = np.array([[0.0, 0.0], [u0, v0], [up, vp]], float)
    cands = np.vstack([grid, base] + ([hc] if hc.size else []))
    sc = _scores(cands, x, y, t, chunk=24)
    starts = _pick(cands, sc, 5, 90.0)

    refined = []
    for u, v in starts:
        refined.append(_optimize(x, y, t, u, v, Tm))
    refined = np.asarray(refined, float)
    rsc = _scores(refined, x, y, t, chunk=8)
    uu, vv = refined[int(np.argmax(rsc))]
    uu, vv = _pattern(x, y, t, float(uu), float(vv))

    final = np.array([[uu, vv], [0.0, 0.0]], float)
    fsc = _scores(final, x, y, t, chunk=2)
    best = final[int(np.argmax(fsc))]
    return float(best[0]), float(best[1])
