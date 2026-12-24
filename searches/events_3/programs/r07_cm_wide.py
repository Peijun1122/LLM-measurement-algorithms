import numpy as np
# Contrast maximisation in a window that moves with the candidate velocity: maximise sum_X W(X)^2 (G*I_w)(X)^2 / sum_k W(X_k)^2,
# I_w = warped event image per polarity. Each Newton step uses three event images (weights 1, t, t^2) = exact second-order Taylor
# model of the warp, so gradient and Hessian come from FFTs at once; damping towards the start value only matters along flat
# (aperture) directions, and the refinement stays within BND of the start. Start: full-window contrast on a velocity grid from
# 8 time slices (all lags at once by FFT cross-correlation of 2-px binned slice images).
# r07: refinement may move up to 250 px/s from the start. r06: band-pass (DoG) instead of Gaussian so event density does not count, events tapered near the sensor border, no damping.
_N = 64; _C = 32
_KY, _KX = np.meshgrid(2 * np.pi * np.fft.fftfreq(_N), 2 * np.pi * np.fft.rfftfreq(_N), indexing="ij"); _K2 = _KX ** 2 + _KY ** 2
R_WIN = 28.0; EPS = 0.0; TAP0 = 26.0; BPH = 4.0; BND = 250.0; NMAX = 10000; SIGS = (2.5, 1.5, 1.0); ITS = 3; ENVP = 0.5
_g = (np.arange(_N) - _C) / R_WIN; _w1 = np.where(np.abs(_g) < 1, np.cos(0.5 * np.pi * _g) ** 2, 0.0); _W2 = np.outer(_w1, _w1) ** 2

def _keep(t, n_max):
    if t.size <= n_max: return np.ones(t.size, bool)
    h = (np.round(t * 1e6).astype(np.int64) * 2654435761) % 4294967296
    return h < n_max / t.size * 4294967296.0

def _splat3(X, Y, t, a):
    n = _N; ok = (np.abs(X) < 30.5) & (np.abs(Y) < 30.5); X, Y, t, a = X[ok], Y[ok], t[ok], a[ok]
    i = np.floor(X); j = np.floor(Y); fx = X - i; fy = Y - j; k = ((j.astype(np.int64) + _C) * n + i.astype(np.int64) + _C); N = n * n
    w00, w10, w01, w11 = a * (1 - fx) * (1 - fy), a * fx * (1 - fy), a * (1 - fx) * fy, a * fx * fy
    kk = np.concatenate([k, k + 1, k + n, k + n + 1]); ww = np.concatenate([w00, w10, w01, w11]); tt = np.concatenate([t, t, t, t])
    return [np.bincount(kk, ww, N).reshape(n, n), np.bincount(kk, ww * tt, N).reshape(n, n), np.bincount(kk, ww * tt * tt, N).reshape(n, n)]

def _wsum(X, Y, t, a2):  # S = sum W(X_k)^2 with gradient and Hessian in w (X_k = x_k - w t_k)
    sx, sy = X / R_WIN, Y / R_WIN; ins = (np.abs(sx) < 1) & (np.abs(sy) < 1); sx, sy, t, a2 = sx[ins], sy[ins], t[ins], a2[ins]
    a, b = 0.5 * np.pi * sx, 0.5 * np.pi * sy; k = 0.5 * np.pi / R_WIN; ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    fx = ca ** 4 * a2; fy = cb ** 4; dfx = -4 * k * ca ** 3 * sa * a2; dfy = -4 * k * cb ** 3 * sb
    ddfx = k * k * (12 * ca ** 2 * sa ** 2 - 4 * ca ** 4) * a2; ddfy = k * k * (12 * cb ** 2 * sb ** 2 - 4 * cb ** 4)
    S = np.sum(fx * fy); g = -np.array([np.sum(t * dfx * fy), np.sum(t * fx * dfy)]); hxy = np.sum(t * t * dfx * dfy)
    return S, g, np.array([[np.sum(t * t * ddfx * fy), hxy], [hxy, np.sum(t * t * fx * ddfy)]])

def _model(x, y, t, a, pol, w, G):
    X = x - w[0] * t; Y = y - w[1] * t; C = 0.0; g = np.zeros(2); H = np.zeros((2, 2)); ir = lambda F: np.fft.irfft2(F, (_N, _N))
    for m in pol:
        I0, I1, I2 = _splat3(X[m], Y[m], t[m], a[m])
        F0, F1, F2 = np.fft.rfft2(I0) * G, np.fft.rfft2(I1) * G, np.fft.rfft2(I2) * G
        J0 = ir(F0); J1x = ir(1j * _KX * F1); J1y = ir(1j * _KY * F1); A = _W2 * J0
        C += np.sum(A * J0); g += 2 * np.array([np.sum(A * J1x), np.sum(A * J1y)])
        hxy = np.sum(_W2 * J1x * J1y) + np.sum(A * ir(-_KX * _KY * F2))
        H += 2 * np.array([[np.sum(_W2 * J1x * J1x) + np.sum(A * ir(-_KX * _KX * F2)), hxy], [hxy, np.sum(_W2 * J1y * J1y) + np.sum(A * ir(-_KY * _KY * F2))]])
    S, gS, HS = _wsum(X, Y, t, a * a); S += 1e-9
    R = C / S; gR = (g - R * gS) / S; HR = (H - R * HS - np.outer(gR, gS) - np.outer(gS, gR)) / S
    return R, gR, HR

_n = 64; _ky, _kx = np.meshgrid(2 * np.pi * np.fft.fftfreq(_n), 2 * np.pi * np.fft.rfftfreq(_n), indexing="ij")
_tp = np.cos(0.5 * np.pi * (np.arange(32) * 2 + 1 - 32) / 33.0) ** 2; _TAP = np.zeros((_n, _n)); _TAP[:32, :32] = np.outer(_tp, _tp)
_ENV = np.fft.irfft2(np.abs(np.fft.rfft2(_TAP)) ** 2, (_n, _n)); _ENV = np.roll(np.roll(_ENV, _n // 2, 0), _n // 2, 1); _ENV = np.maximum(_ENV / _ENV.max(), 0.05)
_VG = np.arange(-600, 601, 15.0); _UX, _UY = np.meshgrid(_VG, _VG, indexing="xy")
def _coarse(x, y, t, p, Tm=0.025, sc=1.0):
    K = 8; dt = 2 * Tm / K; sl = np.clip(((t + Tm) / dt).astype(np.int64), 0, K - 1); G2 = np.exp(-(_kx ** 2 + _ky ** 2) * sc ** 2)
    X = (x + 31.5) / 2; Y = (y + 31.5) / 2; i = np.floor(X); j = np.floor(Y); fx = X - i; fy = Y - j; i = i.astype(np.int64); j = j.astype(np.int64)
    ok = (i >= 0) & (i < 31) & (j >= 0) & (j < 31); tp = np.interp(X, np.arange(32), _tp) * np.interp(Y, np.arange(32), _tp)
    k = j * _n + i; N = _n * _n; Fs = {}
    for pv in (True, False):
        for s in range(K):
            m = ok & (sl == s) & ((p > 0) == pv); kk = k[m]; a = tp[m]; u, v = fx[m], fy[m]
            I = np.bincount(np.concatenate([kk, kk + 1, kk + _n, kk + _n + 1]), np.concatenate([a * (1 - u) * (1 - v), a * u * (1 - v), a * (1 - u) * v, a * u * v]), N)
            Fs[pv, s] = np.fft.rfft2(I.reshape(_n, _n))
    E = np.zeros(_UX.shape); env = _ENV ** ENVP
    for L in range(1, K):
        S = sum(np.conj(Fs[pv, s]) * Fs[pv, s + L] for pv in (True, False) for s in range(K - L))
        Cc = np.fft.irfft2(S * G2, (_n, _n)); Cc = np.roll(np.roll(Cc, _n // 2, 0), _n // 2, 1) / env
        dx = _UX * L * dt / 2 + _n // 2; dy = _UY * L * dt / 2 + _n // 2; okd = (dx >= 0) & (dx < _n - 1) & (dy >= 0) & (dy < _n - 1)
        dx = np.clip(dx, 0, _n - 1.001); dy = np.clip(dy, 0, _n - 1.001); i0 = dx.astype(int); j0 = dy.astype(int); u = dx - i0; v = dy - j0
        E += np.where(okd, Cc[j0, i0] * (1 - u) * (1 - v) + Cc[j0, i0 + 1] * u * (1 - v) + Cc[j0 + 1, i0] * (1 - u) * v + Cc[j0 + 1, i0 + 1] * u * v, 0.0)
    j, i = np.unravel_index(np.argmax(E), E.shape)
    def par(a, b, c): d = a - 2 * b + c; return 0.0 if d >= 0 else 0.5 * (a - c) / d
    ox = par(E[j, i - 1], E[j, i], E[j, i + 1]) if 0 < i < len(_VG) - 1 else 0.0; oy = par(E[j - 1, i], E[j, i], E[j + 1, i]) if 0 < j < len(_VG) - 1 else 0.0
    return np.array([_VG[i] + 15 * ox, _VG[j] + 15 * oy])

def _stap(c):
    s = np.clip((np.abs(c) - TAP0) / (32.0 - TAP0), 0, 1); return np.cos(0.5 * np.pi * s) ** 2

def _refine(x, y, t, p, w0):
    w = w0.copy(); pol = (p > 0, p <= 0); a = _stap(x) * _stap(y)
    for sig in SIGS:
        G = np.exp(-0.5 * _K2 * sig * sig) - (np.exp(-0.5 * _K2 * (BPH * sig) ** 2) if BPH > 0 else 0); tr = sig / 0.025; mu = None
        for it in range(ITS):
            R, g, H = _model(x, y, t, a, pol, w, G)
            lam, V = np.linalg.eigh(0.5 * (H + H.T)); lam = -np.abs(lam)
            if mu is None: mu = EPS * np.abs(lam).max() + 1e-300
            s = -(V @ ((V.T @ (g - mu * (w - w0))) / (lam - mu))); nr = np.hypot(*s)
            if nr > tr: s *= tr / nr
            w = w + s; dv = w - w0; nd = np.hypot(*dv)
            if nd > BND: w = w0 + dv * BND / nd
            if nr < 0.3: break
    return w

def estimate(x, y, t, p):
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float); p = np.asarray(p, float)
    if t.size < 20: return 0.0, 0.0
    k = _keep(t, NMAX); x, y, t, p = x[k], y[k], t[k], p[k]
    w = _refine(x, y, t, p, _coarse(x, y, t, p))
    return float(w[0]), float(w[1])
