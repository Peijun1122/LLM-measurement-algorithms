import numpy as np
from scipy.ndimage import gaussian_filter

_N, _R = 96, 48.0
_B = 6

def _hist(x, y, t, u, v, B=_B, sigma=2.0):
    N, R = _N, _R
    Tm = np.abs(t).max() + 1e-9
    b = np.clip(((t + Tm) / (2.0 * Tm) * B).astype(np.int64), 0, B - 1)
    X = x - u * t + R
    Y = y - v * t + R
    ix = np.floor(X).astype(np.int64); iy = np.floor(Y).astype(np.int64)
    fx = X - ix; fy = Y - iy
    ok = (ix >= 0) & (ix < N - 1) & (iy >= 0) & (iy < N - 1)
    ix = ix[ok]; iy = iy[ok]; fx = fx[ok]; fy = fy[ok]; b = b[ok]
    base = b * (N * N) + iy * N + ix
    n2 = N * N; M = B * n2
    I = (np.bincount(base, (1.0 - fx) * (1.0 - fy), M)
         + np.bincount(base + 1, fx * (1.0 - fy), M)
         + np.bincount(base + N, (1.0 - fx) * fy, M)
         + np.bincount(base + N + 1, fx * fy, M))
    I = I.reshape(B, N, N).astype(float)
    if sigma > 0:
        I = gaussian_filter(I, sigma=(0.0, sigma, sigma), mode='constant')
    return I

def _flow_step(x, y, t, u, v, sigma):
    I = _hist(x, y, t, u, v, _B, sigma)
    Tm = np.abs(t).max() + 1e-9
    dt = 2.0 * Tm / _B
    gx = np.gradient(I, axis=2); gy = np.gradient(I, axis=1)
    Gx = 0.5 * (gx[1:] + gx[:-1]); Gy = 0.5 * (gy[1:] + gy[:-1])
    It = (I[1:] - I[:-1]) / dt
    gxx = Gx * Gx; gyy = Gy * Gy; gxy = Gx * Gy
    Axx = float(np.sum(gxx)); Ayy = float(np.sum(gyy)); Axy = float(np.sum(gxy))
    bx = -float(np.sum(Gx * It)); by = -float(np.sum(Gy * It))
    A = np.array([[Axx, Axy], [Axy, Ayy]])
    A += (1e-7 * np.trace(A) + 1e-30) * np.eye(2)
    du, dv = np.linalg.solve(A, np.array([bx, by]))
    # one robust reweighting pass for entering/leaving-edge outliers
    res = It + du * Gx + dv * Gy
    ar = np.abs(res)
    pos = ar[ar > 0]
    scale = (np.median(pos) if pos.size else 1.0) + 1e-12
    wt = 1.0 / (1.0 + (res / (2.0 * scale)) ** 2)
    Axx = float(np.sum(wt * gxx)); Ayy = float(np.sum(wt * gyy)); Axy = float(np.sum(wt * gxy))
    bx = -float(np.sum(wt * Gx * It)); by = -float(np.sum(wt * Gy * It))
    A = np.array([[Axx, Axy], [Axy, Ayy]])
    A += (1e-7 * np.trace(A) + 1e-30) * np.eye(2)
    try:
        du, dv = np.linalg.solve(A, np.array([bx, by]))
    except Exception:
        du = dv = 0.0
    n = np.hypot(du, dv)
    if not np.isfinite(n):
        return 0.0, 0.0
    if n > 700.0:
        du *= 700.0 / n; dv *= 700.0 / n
    return float(du), float(dv)

def _refine(x, y, t, u0, v0):
    u, v = float(u0), float(v0)
    for sig in (3.0, 2.2, 1.6, 1.2, 1.0):
        du, dv = _flow_step(x, y, t, u, v, sig)
        u += 0.9 * du; v += 0.9 * dv
        n = np.hypot(u, v)
        if n > 900.0:
            u *= 900.0 / n; v *= 900.0 / n
    return u, v

def _sharp(x, y, t, u, v):
    I = _hist(x, y, t, u, v, B=1, sigma=1.0)[0]
    s = float(I.sum())
    return float(np.sum(I * I) - s * s / I.size)

def _phase_start(x, y, t):
    if t.size < 16:
        return 0.0, 0.0
    H = lambda k: np.histogram2d(y[k], x[k], bins=64, range=[[-32, 32], [-32, 32]])[0]
    w = np.outer(np.hanning(64), np.hanning(64))
    A = H(t < 0) * w; B = H(t >= 0) * w
    F = np.fft.fft2(B) * np.conj(np.fft.fft2(A))
    C = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
    j, i = np.unravel_index(C.argmax(), C.shape)
    j, i = (j + 32) % 64 - 32, (i + 32) % 64 - 32
    d = t[t >= 0].mean() - t[t < 0].mean() if np.any(t >= 0) and np.any(t < 0) else 0.0
    if abs(d) < 1e-9:
        return 0.0, 0.0
    u, v = i / d, j / d
    n = np.hypot(u, v)
    if n > 800.0:
        u *= 800.0 / n; v *= 800.0 / n
    return float(u), float(v)

def estimate(x, y, t, p):
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float)
    if t.size < 16:
        return 0.0, 0.0
    tc = t - t.mean(); d = tc @ tc + 1e-18
    ur = float(np.clip((tc @ x) / d, -800.0, 800.0))
    vr = float(np.clip((tc @ y) / d, -800.0, 800.0))
    up, vp = _phase_start(x, y, t)
    starts = [(0.0, 0.0), (ur, vr), (up, vp)]
    cands = list(starts)
    for u0, v0 in starts:
        cands.append(_refine(x, y, t, u0, v0))
    best = cands[0]; bs = -np.inf
    for u, v in cands:
        sc = _sharp(x, y, t, u, v)
        if sc > bs:
            bs = sc; best = (u, v)
    return float(best[0]), float(best[1])
