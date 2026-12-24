import numpy as np
# r04 with a sharper final smoothing (sigma 0.7 px instead of 1.2). Contrast maximisation of per-polarity Gaussian-smoothed warped-event images; Fourier-domain gradient/Hessian Newton on multi-resolution grids (coarse sigma on coarse grids).
# Three centre windows (Gaussian at warped t=0 positions): wide R=20 coarse-to-fine from a cross-correlation start, then R=12 and R=8 warm-started in a chain (fine level only).
# Lepski's rule (sandwich covariance H^-1 J H^-1) returns the widest window that agrees with every narrower one.
_KAPPA = 3.0
_G = {}


def _grid(N):
    if N not in _G:
        k = 2.0 * np.pi * np.fft.fftfreq(N); kr = 2.0 * np.pi * np.fft.rfftfreq(N)
        RX = np.broadcast_to(kr[None, :], (N, kr.size)).copy(); RY = np.broadcast_to(k[:, None], (N, kr.size)).copy(); RW = np.ones(kr.size) * 2.0; RW[0] = 1.0
        if N % 2 == 0: RW[-1] = 1.0
        _G[N] = (RX, RY, RW, RX ** 2 + RY ** 2)
    return _G[N]


def _idx(X, Y, N):
    a = X + N / 2; b = Y + N / 2; i = np.floor(a); j = np.floor(b); fa = a - i; fb = b - j
    ok = (i >= 0) & (j >= 0) & (i < N - 1) & (j < N - 1); k = (j * N + i).astype(np.int64); k[~ok] = 0
    return k, ((1 - fa) * (1 - fb) * ok, fa * (1 - fb) * ok, (1 - fa) * fb * ok, fa * fb * ok)


def _splat(k, c, W, N):
    M = N * N; return [(np.bincount(k, c[0] * w, M) + np.bincount(k + 1, c[1] * w, M) + np.bincount(k + N, c[2] * w, M) + np.bincount(k + N + 1, c[3] * w, M)).reshape(N, N) for w in W]


def _gather(I, k, c, N):
    f = I.ravel(); return f[k] * c[0] + f[k + 1] * c[1] + f[k + N] * c[2] + f[k + N + 1] * c[3]


def _init(x, y, t):
    e = t < 0; l = ~e; N = 48
    if e.sum() < 5 or l.sum() < 5: return 0.0, 0.0
    ke, ce = _idx(x[e] / 2, y[e] / 2, N); kl, cl = _idx(x[l] / 2, y[l] / 2, N); A = _splat(ke, ce, [np.ones(e.sum())], N)[0]; B = _splat(kl, cl, [np.ones(l.sum())], N)[0]
    RX, RY, RW, K2 = _grid(N); C = np.fft.irfft2(np.fft.rfft2(B) * np.conj(np.fft.rfft2(A)) * np.exp(-0.5 * K2), (N, N))
    m = 9; C = np.fft.fftshift(C)[N // 2 - m:N // 2 + m + 1, N // 2 - m:N // 2 + m + 1]
    j, i = np.unravel_index(np.argmax(C), C.shape); dt = t[l].mean() - t[e].mean()
    return 2.0 * (i - m) / dt, 2.0 * (j - m) / dt


# levels: (sigma in pixels, grid spacing h, iterations)
_FULL = ((4.0, 4, 1), (4.0, 2, 1), (2.0, 2, 2), (0.7, 1, 2))
_FINE = ((0.7, 1, 2),)
_MID = _FINE
_RM = 12.0


def _solve(x, y, t, pols, u, v, wfun, sched, Tm):
    for sig, h, it in sched:
        N = 96 // h; RX, RY, RW, K2 = _grid(N); s2 = (sig / h) ** 2; Gr = np.exp(-K2 * s2); G = Gr * RW; xs = x / h; ys = y / h
        for n_ in range(it):
            last = n_ == it - 1 and h == 1
            X = xs - u * t / h; Y = ys - v * t / h; w = wfun(u, v)
            g = np.zeros(2); H = np.zeros((2, 2)); J = np.zeros((2, 2))
            for m in pols:
                k, c = _idx(X[m], Y[m], N); wm = w[m]; tm = t[m]
                A, B, C = [np.fft.rfft2(I) for I in _splat(k, c, [wm, wm * tm, wm * tm * tm], N)]
                cAB = np.imag(np.conj(A) * B) * G; Q = (np.abs(B) ** 2 - np.real(np.conj(A) * C)) * G
                g += -2.0 * np.array([np.sum(cAB * RX), np.sum(cAB * RY)])
                QX = Q * RX; H += 2.0 * np.array([[np.sum(QX * RX), np.sum(QX * RY)], [0.0, np.sum(Q * RY * RY)]])
                if last:
                    Gs = Gr * A * (N * N)
                    gx = 2.0 * wm * tm * _gather(np.fft.irfft2(Gs * (-1j * RX), (N, N)), k, c, N); gy = 2.0 * wm * tm * _gather(np.fft.irfft2(Gs * (-1j * RY), (N, N)), k, c, N)
                    J += np.array([[gx @ gx, gx @ gy], [gx @ gy, gy @ gy]])
            H[1, 0] = H[0, 1]; g = g / h; H = H / (h * h); J = J / (h * h)
            lam, V = np.linalg.eigh(H); lam = -np.maximum(np.abs(lam), 1e-6 * np.abs(lam).max() + 1e-300)
            s = -(V @ ((V.T @ g) / lam)); nr = np.hypot(*s); s = s * min(1.0, (sig / Tm) / (nr + 1e-12)); u += s[0]; v += s[1]
    Hi = V @ np.diag(1.0 / lam) @ V.T; return u, v, Hi @ J @ Hi + 1e-6 * np.eye(2)


def estimate(x, y, t, p):
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float)
    if t.size < 16: return 0.0, 0.0
    Tm = np.abs(t).max() + 1e-9; pos = p > 0; pols = [m for m in (pos, ~pos) if m.sum() >= 3]
    gw = lambda R: (lambda u, v: np.exp(-0.5 * ((x - u * t) ** 2 + (y - v * t) ** 2) / R ** 2))
    u, v = _init(x, y, t)
    uw, vw, Cw = _solve(x, y, t, pols, u, v, gw(20.0), _FULL, Tm)
    um, vm, Cm = _solve(x, y, t, pols, uw, vw, gw(_RM), _MID, Tm)
    un, vn, Cn = _solve(x, y, t, pols, um, vm, gw(8.0), _MID, Tm)
    res = [(uw, vw, Cw), (um, vm, Cm), (un, vn, Cn)]
    for a in range(len(res)):
        ua = np.array(res[a][:2]); ok = True
        for b in range(a + 1, len(res)):
            d = ua - np.array(res[b][:2])
            if d @ np.linalg.solve(res[b][2], d) > _KAPPA ** 2: ok = False; break
        if ok: return float(ua[0]), float(ua[1])
    return float(un), float(vn)
