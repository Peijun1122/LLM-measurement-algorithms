import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

_N = 88
_R = 44.0
_WC = {}
_KC = {}


def _weight(n, sig):
    key = (int(n), round(float(sig), 4))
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


def _scores(cands, x, y, t, sig=1.0, n=_N, R=_R, chunk=24):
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


def _kernels(n, sig):
    key = (int(n), round(float(sig), 4))
    z = _KC.get(key)
    if z is None:
        fy = np.fft.fftfreq(n)[:, None]
        fx = np.fft.rfftfreq(n)[None, :]
        kx = 2.0 * np.pi * fx
        ky = 2.0 * np.pi * fy
        G = np.exp(-0.5 * sig * sig * (kx * kx + ky * ky))
        Wx = G * (1j * kx)
        Wy = G * (1j * ky)
        Wxx = G * (-(kx * kx))
        Wxy = G * (-(kx * ky))
        Wyy = G * (-(ky * ky))
        z = (G, Wx, Wy, Wxx, Wxy, Wyy)
        _KC[key] = z
    return z


def _moments(x, y, t, u, v, sig=1.0, n=_N, R=_R):
    X = x - u * t + R
    Y = y - v * t + R
    ix = np.floor(X).astype(np.int64)
    iy = np.floor(Y).astype(np.int64)
    ax = X - ix
    ay = Y - iy
    ok = (ix >= 0) & (ix < n - 1) & (iy >= 0) & (iy < n - 1)
    if not np.any(ok):
        return 0.0, 0.0, 0.0, 0.0, 0.0, -1.0
    NN = n * n
    idx = (iy * n + ix)[ok]
    fx, fy = ax[ok], ay[ok]
    tt = t[ok]
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy
    layers = []
    for ww in (np.ones_like(tt), tt, tt * tt):
        H = (np.bincount(idx, ww * w00, NN)
             + np.bincount(idx + 1, ww * w10, NN)
             + np.bincount(idx + n, ww * w01, NN)
             + np.bincount(idx + n + 1, ww * w11, NN))
        layers.append(H.reshape(n, n))
    M0 = float(layers[0].sum())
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
    scale = float(NN)
    score = scale * float(np.sum(J0 * J0)) - M0 * M0
    gu = 2.0 * scale * float(np.sum(J0 * J1x))
    gv = 2.0 * scale * float(np.sum(J0 * J1y))
    Huu = 2.0 * scale * float(np.sum(J1x * J1x + J0 * J2xx))
    Huv = 2.0 * scale * float(np.sum(J1x * J1y + J0 * J2xy))
    Hvv = 2.0 * scale * float(np.sum(J1y * J1y + J0 * J2yy))
    return gu, gv, Huu, Huv, Hvv, score


def _newton(x, y, t, u, v, sig, Tm, iters=4):
    u = float(np.clip(u, -900.0, 900.0))
    v = float(np.clip(v, -900.0, 900.0))
    for _ in range(iters):
        gu, gv, Huu, Huv, Hvv, sc = _moments(x, y, t, u, v, sig)
        H = np.array([[Huu, Huv], [Huv, Hvv]], float)
        lam, V = np.linalg.eigh(H)
        mx = max(float(np.max(np.abs(lam))), 1e-30)
        floor = max(1e-10 * mx, 1e-30)
        lam = np.where(lam < -floor, lam, -np.maximum(floor, 0.05 * mx))
        g = np.array([gu, gv], float)
        step = -(V @ ((V.T @ g) / lam))
        nrm = float(np.hypot(step[0], step[1]))
        if not np.isfinite(nrm) or nrm < 0.03:
            break
        cap = 1.8 / max(Tm, 1e-6)
        if sig < 1.36:
            cap *= 0.55
        if nrm > cap:
            step *= cap / nrm
        u = float(np.clip(u + step[0], -900.0, 900.0))
        v = float(np.clip(v + step[1], -900.0, 900.0))
    return u, v


def _pair_votes(x, y, t, p):
    E = t.size
    if E < 30:
        return np.zeros((0, 2))
    span = float(t[-1] - t[0])
    if span <= 1e-8:
        return np.zeros((0, 2))

    M = min(E, 1600)
    if E > M:
        sel = np.linspace(0, E - 1, M).astype(np.int64)
    else:
        sel = np.arange(E)
    xs, ys, ts, ps = x[sel], y[sel], t[sel], (p[sel] > 0)

    VMAX, BW, NB = 900.0, 20.0, 90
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
        iu = np.floor((du + VMAX) / BW).astype(np.int64)
        iv = np.floor((dv + VMAX) / BW).astype(np.int64)
        iu = np.clip(iu, 0, NB - 1)
        iv = np.clip(iv, 0, NB - 1)
        flat = (iu * NB + iv)[valid]
        hist += np.bincount(flat, minlength=NB * NB)
    hist = hist.reshape(NB, NB)
    if hist.sum() < 20.0:
        return np.zeros((0, 2))

    wh = gaussian_filter(hist, 1.15, mode='constant')
    bg = gaussian_filter(hist, 8.0, mode='constant')
    ratio = wh / (bg + 6.0)

    def peak_list(score, count):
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

    pk_raw = peak_list(wh, 6)
    pk_ratio = peak_list(ratio, 6)
    pk = []
    for q in pk_raw + pk_ratio:
        if all((q[0] - z[0]) ** 2 + (q[1] - z[1]) ** 2 > 45.0 ** 2
               for z in pk):
            pk.append(q)
    return np.asarray(pk, float) if pk else np.zeros((0, 2))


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
    j, i = (j + 32) % 64 - 32, (i + 32) % 64 - 32
    dt = float(t[pos].mean() - t[neg].mean())
    if abs(dt) < 1e-9:
        return 0.0, 0.0
    u, v = i / dt, j / dt
    r = np.hypot(u, v)
    if r > 900.0:
        u *= 900.0 / r
        v *= 900.0 / r
    return float(u), float(v)


def _polish(cur, x, y, t, steps):
    offs = np.array([
        [-1, -1], [-1, 0], [-1, 1],
        [0, -1], [0, 0], [0, 1],
        [1, -1], [1, 0], [1, 1]
    ], float)
    cur = np.asarray(cur, float)
    for step in steps:
        trial = np.clip(cur[None, :] + offs * float(step), -900.0, 900.0)
        sc = _scores(trial, x, y, t, sig=1.0, chunk=9)
        cur = trial[int(np.argmax(sc))]
    return cur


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
    if d < 1e-16:
        ur = vr = 0.0
    else:
        ur = float(np.clip((tc @ x) / d, -900.0, 900.0))
        vr = float(np.clip((tc @ y) / d, -900.0, 900.0))
    up, vp = _phase(x, y, t)
    base = np.array([[0.0, 0.0], [ur, vr], [up, vp]], float)

    pv = _pair_votes(x, y, t, p)

    vals = np.arange(-700.0, 701.0, 140.0)
    U, V = np.meshgrid(vals, vals, indexing='ij')
    grid = np.column_stack((U.ravel(), V.ravel()))
    extra = np.vstack([base] + ([pv] if pv.size else []))
    allc = np.vstack([grid, extra])

    if t.size > 3000:
        ii = np.linspace(0, t.size - 1, 3000).astype(np.int64)
        xs, ys, ts = x[ii], y[ii], t[ii]
    else:
        xs, ys, ts = x, y, t
    sc = _scores(allc, xs, ys, ts, sig=2.0, chunk=24)
    starts = _pick(allc, sc, 7, 55.0)

    # Keep the strongest direct pair-vote modes even if a coarse score missed them.
    if pv.size:
        psc = _scores(pv, xs, ys, ts, sig=2.0, chunk=12)
        order = np.argsort(-psc)
        for k in order[:2]:
            q = pv[int(k)]
            if all((q[0] - z[0]) ** 2 + (q[1] - z[1]) ** 2 > 40.0 ** 2
                   for z in starts):
                starts = np.vstack([starts, q[None, :]])

    refined = []
    for u, v in starts:
        u, v = _newton(x, y, t, float(u), float(v), 2.2, Tm, iters=3)
        u, v = _newton(x, y, t, u, v, 1.4, Tm, iters=3)
        u, v = _newton(x, y, t, u, v, 1.0, Tm, iters=4)
        refined.append((u, v))
    refined = np.asarray(refined, float)

    cand = np.vstack([refined, base])
    sc2 = _scores(cand, x, y, t, sig=1.0, chunk=12)
    best_i = int(np.argmax(sc2))
    best_vel = cand[best_i].copy()

    polished = _polish(best_vel, x, y, t, (1.0, 0.5, 0.25, 0.125))
    final = np.vstack([polished[None, :], cand])
    fsc = _scores(final, x, y, t, sig=1.0, chunk=12)
    ans = final[int(np.argmax(fsc))]
    return float(ans[0]), float(ans[1])
