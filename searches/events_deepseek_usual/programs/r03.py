import numpy as np
from scipy.ndimage import gaussian_filter

_WCACHE = {}

def _freq_weight(n, sig):
    key = (int(n), round(float(sig), 4))
    w = _WCACHE.get(key)
    if w is None:
        fy = np.fft.fftfreq(n)[:, None]
        fx = np.fft.rfftfreq(n)[None, :]
        h2 = np.exp(-4.0 * np.pi * np.pi * sig * sig * (fy * fy + fx * fx))
        col = np.ones(n // 2 + 1)
        col[1:-1] = 2.0
        w = h2 * col[None, :]
        _WCACHE[key] = w
    return w

def _scores(cands, x, y, t, sig, n, R, chunk=44):
    cands = np.asarray(cands, float).reshape(-1, 2)
    K = cands.shape[0]
    out = np.zeros(K)
    if K == 0 or t.size == 0:
        return out
    W = _freq_weight(n, sig)
    NN = n * n
    xs, ys, ts = x[None, :], y[None, :], t[None, :]
    for s in range(0, K, chunk):
        e = min(K, s + chunk)
        B = e - s
        X = xs - cands[s:e, 0][:, None] * ts + R
        Y = ys - cands[s:e, 1][:, None] * ts + R
        ix = np.floor(X).astype(np.int64)
        iy = np.floor(Y).astype(np.int64)
        fx = X - ix
        fy = Y - iy
        ok = (ix >= 0) & (ix < n - 1) & (iy >= 0) & (iy < n - 1)
        if not np.any(ok):
            continue
        row = (np.arange(B, dtype=np.int64) * NN)[:, None]
        idx = (row + iy * n + ix)[ok]
        ax, ay = fx[ok], fy[ok]
        H = np.bincount(idx, (1.0 - ax) * (1.0 - ay), minlength=B * NN)
        H += np.bincount(idx + 1, ax * (1.0 - ay), minlength=B * NN)
        H += np.bincount(idx + n, (1.0 - ax) * ay, minlength=B * NN)
        H += np.bincount(idx + n + 1, ax * ay, minlength=B * NN)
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
        if all(np.sum((c - q) ** 2) >= r2 for q in out):
            out.append(c.copy())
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
    hist = lambda m: np.histogram2d(y[m], x[m], bins=64, range=[[-32, 32], [-32, 32]])[0] * win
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
    if r > 800.0:
        u *= 800.0 / r; v *= 800.0 / r
    return float(u), float(v)

_N = 112
_R = 56.0

def _density(x, y, t, u, v, sigma):
    n, R = _N, _R
    X, Y = x - u * t + R, y - v * t + R
    ix, iy = np.floor(X).astype(np.int64), np.floor(Y).astype(np.int64)
    fx, fy = X - ix, Y - iy
    ok = (ix >= 0) & (ix < n - 1) & (iy >= 0) & (iy < n - 1)
    M = n * n
    I = np.zeros(M)
    if np.any(ok):
        idx = (iy * n + ix)[ok]
        ax, ay = fx[ok], fy[ok]
        I = (np.bincount(idx, (1.0 - ax) * (1.0 - ay), M)
             + np.bincount(idx + 1, ax * (1.0 - ay), M)
             + np.bincount(idx + n, (1.0 - ax) * ay, M)
             + np.bincount(idx + n + 1, ax * ay, M))
    J = gaussian_filter(I.reshape(n, n), sigma=sigma, mode='constant')
    return J, float(np.sum(J * J))

def _moments(x, y, t, u, v, sigma):
    n, R = _N, _R
    X, Y = x - u * t + R, y - v * t + R
    ix, iy = np.floor(X).astype(np.int64), np.floor(Y).astype(np.int64)
    fx, fy = X - ix, Y - iy
    ok = (ix >= 0) & (ix < n - 1) & (iy >= 0) & (iy < n - 1)
    M = n * n
    if not np.any(ok):
        z = np.zeros(n * n)
        return z.reshape(n, n), z.reshape(n, n), z.reshape(n, n), 0.0
    idx = (iy * n + ix)[ok]
    ax, ay = fx[ok], fy[ok]
    w00, w10 = (1.0 - ax) * (1.0 - ay), ax * (1.0 - ay)
    w01, w11 = (1.0 - ax) * ay, ax * ay
    layers = []
    for ww in (np.ones(ax.size), t[ok], t[ok] * t[ok]):
        H = (np.bincount(idx, ww * w00, M) + np.bincount(idx + 1, ww * w10, M)
             + np.bincount(idx + n, ww * w01, M) + np.bincount(idx + n + 1, ww * w11, M))
        layers.append(gaussian_filter(H.reshape(n, n), sigma=sigma, mode='constant'))
    J0, J1, J2 = layers
    return J0, J1, J2, float(np.sum(J0 * J0))

def _optimize(x, y, t, u, v, sigma, nit, Tm):
    for _ in range(nit):
        J0, J1, J2, score = _moments(x, y, t, u, v, sigma)
        J1y, J1x = np.gradient(J1)
        J2y, J2x = np.gradient(J2)
        J2yy = np.gradient(J2y, axis=0)
        J2xx = np.gradient(J2x, axis=1)
        J2xy = 0.5 * (np.gradient(J2x, axis=0) + np.gradient(J2y, axis=1))
        gu = 2.0 * float(np.sum(J0 * J1x))
        gv = 2.0 * float(np.sum(J0 * J1y))
        Huu = 2.0 * float(np.sum(J1x * J1x + J0 * J2xx))
        Huv = 2.0 * float(np.sum(J1x * J1y + J0 * J2xy))
        Hvv = 2.0 * float(np.sum(J1y * J1y + J0 * J2yy))
        H = np.array([[Huu, Huv], [Huv, Hvv]])
        lam, V = np.linalg.eigh(H)
        mx = max(float(np.max(np.abs(lam))), 1e-30)
        floor = max(1e-8 * mx, 1e-30)
        lam = np.where(lam < -floor, lam, -max(floor, 0.02 * mx))
        g = np.array([gu, gv])
        step = -(V @ ((V.T @ g) / lam))
        nrm = float(np.hypot(step[0], step[1]))
        if not np.isfinite(nrm) or nrm < 1e-4:
            break
        cap = 0.8 * sigma / max(Tm, 1e-6)
        if nrm > cap:
            step *= cap / nrm
        accepted = False
        for _b in range(4):
            un, vn = u + step[0], v + step[1]
            _, en = _density(x, y, t, un, vn, sigma)
            if en >= score - 1e-12 * abs(score):
                u, v = un, vn
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
    return float(u), float(v)

def estimate(x, y, t, p):
    x, y, t = np.asarray(x, float), np.asarray(y, float), np.asarray(t, float)
    if t.size < 16:
        return 0.0, 0.0
    Tm = max(abs(t).min(), abs(t).max(), 1e-6)
    tc = t - t.mean()
    den = float(tc @ tc) + 1e-18
    ur = float(np.clip((tc @ x) / den, -800.0, 800.0))
    vr = float(np.clip((tc @ y) / den, -800.0, 800.0))
    up, vp = _phase(x, y, t)

    vals = np.arange(-700.0, 701.0, 100.0)
    U, V = np.meshgrid(vals, vals, indexing='ij')
    grid = np.column_stack([U.ravel(), V.ravel()])
    cands = np.vstack([grid, np.array([[0.0, 0.0], [ur, vr], [up, vp]])])
    sc = _scores(cands, 0.5 * x, 0.5 * y, 0.5 * t, 2.25, 56, 28.0)
    cur = _pick(cands, sc, 5, 170.0)
    starts = np.vstack([cur, np.array([[0.0, 0.0], [ur, vr], [up, vp]])])

    refined, rscore = [], []
    for u, v in starts:
        uu, vv = _optimize(x, y, t, u, v, 3.0, 3, Tm)
        refined.append((uu, vv))
        _, s = _density(x, y, t, uu, vv, 1.6)
        rscore.append(s)
    refined = np.asarray(refined, float)
    order = np.argsort(-np.asarray(rscore))[:4]

    stage2, s2 = [], []
    for i in order:
        uu, vv = _optimize(x, y, t, refined[i, 0], refined[i, 1], 1.6, 3, Tm)
        stage2.append((uu, vv))
        _, s = _density(x, y, t, uu, vv, 1.0)
        s2.append(s)
    stage2 = np.asarray(stage2, float)
    order2 = np.argsort(-np.asarray(s2))[:2]

    final = [(0.0, 0.0)]
    for i in order2:
        final.append(_optimize(x, y, t, stage2[i, 0], stage2[i, 1], 1.0, 4, Tm))
    best, bs = (0.0, 0.0), -np.inf
    for u, v in final:
        _, s = _density(x, y, t, u, v, 1.0)
        if s > bs:
            bs, best = s, (u, v)
    return float(best[0]), float(best[1])
