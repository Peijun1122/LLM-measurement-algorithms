import numpy as np


# ---------- exact 2-D Gaussian-smoothed warped-event contrast ----------
def _freq_weight(n, sig):
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.rfftfreq(n)[None, :]
    h = np.exp(-4.0 * np.pi * np.pi * sig * sig * (fy * fy + fx * fx))
    col = np.ones(n // 2 + 1)
    col[1:-1] = 2.0
    w = h * col[None, :]
    w[0, 0] = 0.0
    return w


def _scores(cands, x, y, t, sig=1.0, n=112, chunk=20):
    cands = np.asarray(cands, float).reshape(-1, 2)
    K = cands.shape[0]
    out = np.zeros(K)
    if K == 0 or t.size == 0:
        return out

    W = _freq_weight(n, sig)
    R = n * 0.5
    NN = n * n
    xs = x[None, :]
    ys = y[None, :]
    ts = t[None, :]

    for s0 in range(0, K, chunk):
        s1 = min(K, s0 + chunk)
        B = s1 - s0
        X = xs - cands[s0:s1, 0][:, None] * ts + R
        Y = ys - cands[s0:s1, 1][:, None] * ts + R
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

        H = np.bincount(idx, (1.0 - ax) * (1.0 - ay), minlength=B * NN)
        H += np.bincount(idx + 1, ax * (1.0 - ay), minlength=B * NN)
        H += np.bincount(idx + n, (1.0 - ax) * ay, minlength=B * NN)
        H += np.bincount(idx + n + 1, ax * ay, minlength=B * NN)

        F = np.fft.rfft2(H.reshape(B, n, n), axes=(1, 2))
        F[:, 0, 0] = 0.0
        P = F.real * F.real + F.imag * F.imag
        out[s0:s1] = np.sum(P * W[None, :, :], axis=(1, 2))
    return out


# ---------- 3-D Fourier-plane global search ----------
def _fourier_global_scores(cands, x, y, t, n=112, B=96, Tpad=256, sig=1.0):
    cands = np.asarray(cands, float).reshape(-1, 2)
    span = float(t.max() - t.min())
    if t.size < 16 or span <= 1e-9:
        return np.zeros(cands.shape[0])

    # Bilinear space and time splatting into a 3-D event tensor.
    ix = np.floor(x + n * 0.5).astype(np.int64)
    iy = np.floor(y + n * 0.5).astype(np.int64)
    fx = x + n * 0.5 - ix
    fy = y + n * 0.5 - iy
    ok = (ix >= 0) & (ix < n - 1) & (iy >= 0) & (iy < n - 1)

    rt = (t - t.min()) / span * (B - 1)
    it = np.floor(rt).astype(np.int64)
    it = np.clip(it, 0, B - 2)
    ft = rt - it
    dt_bin = span / (B - 1)

    xs0, ys0 = ix[ok], iy[ok]
    fx, fy, ft = fx[ok], fy[ok], ft[ok]
    it = it[ok]
    NN = n * n

    all_idx = []
    all_w = []
    for dx in (0, 1):
        wx = fx if dx else (1.0 - fx)
        for dy in (0, 1):
            wy = fy if dy else (1.0 - fy)
            iyy = ys0 + dy
            ixx = xs0 + dx
            for dt in (0, 1):
                wt = ft if dt else (1.0 - ft)
                b = it + dt
                all_idx.append((b * n + iyy) * n + ixx)
                all_w.append(wx * wy * wt)

    idx = np.concatenate(all_idx)
    ww = np.concatenate(all_w)
    grid = np.bincount(idx, ww, minlength=B * NN).astype(float).reshape(B, n, n)

    data = np.zeros((n, n, Tpad), float)
    data[:, :, :B] = np.transpose(grid, (1, 2, 0))

    # rfftn halves the last (time) axis; spatial axes remain full.
    F = np.fft.rfftn(data, axes=(0, 1, 2))
    Tq = Tpad // 2 + 1
    F2 = F.reshape(NN, Tq)

    fyq = np.fft.fftfreq(n)  # cycles per pixel
    fxq = np.fft.fftfreq(n)
    KX, KY = np.meshgrid(fxq, fyq)
    KXf = KX.ravel()
    KYf = KY.ravel()

    # One representative from each +k / -k pair.
    sel = (KXf > 0.0) | ((KXf == 0.0) & (KYf > 0.0))
    flat_all = np.arange(NN)
    kidx = flat_all[sel]
    fx_s = KXf[sel]
    fy_s = KYf[sel]
    iy_all = flat_all // n
    ix_all = flat_all % n
    ny = (-iy_all) % n
    nx = (-ix_all) % n
    partner = ny * n + nx

    Wsp = np.exp(-4.0 * np.pi * np.pi * sig * sig * (fx_s * fx_s + fy_s * fy_s))
    qscale = -Tpad * dt_bin  # desired omega = -k dot w

    K = cands.shape[0]
    out = np.zeros(K)
    scale = 2.0  # account for the omitted -k partner
    chunk = 32

    for s0 in range(0, K, chunk):
        s1 = min(K, s0 + chunk)
        Bc = s1 - s0
        U = cands[s0:s1, 0][:, None]
        V = cands[s0:s1, 1][:, None]

        q = (fx_s[None, :] * U + fy_s[None, :] * V) * qscale
        neg = q < 0.0
        q = np.abs(q)
        row = np.where(neg, partner[kidx][None, :], kidx[None, :])

        q = np.clip(q, 0.0, Tq - 1.001)
        q0 = np.floor(q).astype(np.int64)
        frac = q - q0

        val = (1.0 - frac) * F2[row, q0] + frac * F2[row, q0 + 1]
        power = val.real * val.real + val.imag * val.imag
        out[s0:s1] = scale * np.sum(power * Wsp[None, :], axis=1)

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
    neg = t < 0.0
    pos = t >= 0.0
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


def _pattern(starts, x, y, t, stages, n=112, chunk=20):
    cur = np.clip(np.asarray(starts, float), -800.0, 800.0)
    K = cur.shape[0]
    offs = np.array([
        [-1, -1], [-1, 0], [-1, 1],
        [0, -1], [0, 0], [0, 1],
        [1, -1], [1, 0], [1, 1]
    ], float)

    for sig, steps in stages:
        for step in steps:
            trial = cur[:, None, :] + offs[None, :, :] * float(step)
            flat = np.clip(trial.reshape(-1, 2), -800.0, 800.0)
            sc = _scores(flat, x, y, t, sig=sig, n=n, chunk=chunk).reshape(K, 9)
            idx = np.argmax(sc, axis=1)
            cur = trial[np.arange(K), idx]
            cur = np.clip(cur, -800.0, 800.0)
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
        ur = float(np.clip((tc @ x) / d, -800.0, 800.0))
        vr = float(np.clip((tc @ y) / d, -800.0, 800.0))
    up, vp = _phase(x, y, t)

    # Global velocity search through the 3-D Fourier constant-velocity slice.
    vals = np.arange(-800.0, 801.0, 40.0)
    U, V = np.meshgrid(vals, vals, indexing='ij')
    grid = np.column_stack((U.ravel(), V.ravel()))
    base = np.array([[0.0, 0.0], [ur, vr], [up, vp]], float)
    allc = np.vstack([grid, base])

    fs = _fourier_global_scores(allc, x, y, t, n=112, B=96, Tpad=256, sig=1.0)
    starts = _pick(allc, fs, 6, 120.0)
    starts = np.vstack([starts, base]) if starts.size else base

    # Deterministic time-balanced cap for the broad stages.
    if t.size > 5000:
        ii = np.linspace(0, t.size - 1, 5000).astype(np.int64)
        xs, ys, ts = x[ii], y[ii], t[ii]
    else:
        xs, ys, ts = x, y, t

    stages = [
        (2.4, (40.0, 20.0)),
        (1.45, (10.0, 5.0)),
        (1.0, (2.5, 1.25, 0.625, 0.3125)),
    ]
    refined = _pattern(starts, xs, ys, ts, stages, n=112)

    # Final polishing and exact comparison on all events.
    refined = _pattern(refined, x, y, t,
                       [(1.0, (0.5, 0.25, 0.125))], n=112)

    final = np.vstack([refined, base])
    fsc = _scores(final, x, y, t, sig=1.0, n=112, chunk=16)
    best = final[int(np.argmax(fsc))]
    return float(best[0]), float(best[1])
