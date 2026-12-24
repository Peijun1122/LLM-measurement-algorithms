import numpy as np
# Contrast maximisation with a square flat-top centre window (flat to 7.2 px, cos^2 taper to 0 at 19.2 px) on warped t=0 positions; Fourier low-k coarse search; half-pixel image refinement.
# Refinement: half-pixel splat image, Gaussian smoothing 3 then 1.5 px, exact quadratic fits from 6 evaluations, window weights frozen per step.
_SW = 12.0
_L = 128.0; _K0 = 2 * np.pi / _L
def _pw(z, M):
    P = np.empty((M + 1, z.size), complex); P[0] = 1.0; P[1:] = np.cumprod(np.broadcast_to(z, (M, z.size)), axis=0); return P
def _coarse(x, y, t, p, a, B=10):
    Tm = 0.025; b = np.clip(((t + Tm) / (2 * Tm) * B).astype(int), 0, B - 1); tb = (np.arange(B) + 0.5) / B * 2 * Tm - Tm
    best = np.zeros(2)
    for M, step, half, sig in ((6, 50.0, 700.0, 5.0), (12, 12.0, 60.0, 2.5)):
        m = np.arange(-M, M + 1); n = np.arange(0, M + 1); kx = _K0 * m; ky = _K0 * n
        Ex = _pw(np.exp(-1j * _K0 * x), M); Ex = np.concatenate((np.conj(Ex[:0:-1]), Ex), 0); Ey = _pw(np.exp(-1j * _K0 * y), M)
        A = np.zeros((2, B, m.size, n.size), complex)
        for q, mq in enumerate((p > 0, p <= 0)):
            for bi in range(B):
                s = mq & (b == bi)
                if s.any(): A[q, bi] = (Ex[:, s] * a[s]) @ Ey[:, s].T
        G2 = np.exp(-(kx[:, None] ** 2 + ky[None, :] ** 2) * sig * sig); G2[M, 0] = 0
        G2[:M, 0] = 0  # half-plane: drop duplicate conjugate row
        g = np.arange(-half, half + 1e-9, step); U = best[0] + g; V = best[1] + g
        Px = np.exp(1j * np.einsum("c,k,b->cbk", U, kx, tb)); Py = np.exp(1j * np.einsum("c,k,b->cbk", V, ky, tb))
        C = np.zeros((g.size, g.size))
        for q in range(2):
            Q = Px[:, :, :, None] * A[q][None]; S = np.einsum("ibmn,jbn->ijmn", Q, Py, optimize=True); C += (np.abs(S) ** 2 * G2).sum((2, 3))
        i, j = np.unravel_index(C.argmax(), C.shape); best = np.array([U[i], V[j]])
    return best
import scipy.fft as _sf
def _kf(sig, n, h):
    fy = np.fft.fftfreq(n)[:, None]; fx = np.fft.rfftfreq(n)[None, :]; K = np.exp(-4 * (np.pi * sig / h) ** 2 * (fx ** 2 + fy ** 2)); K[:, 1:-1] *= 2; K[0, 0] = 0; return K
_LV = {3.0: (96, 1.0, _kf(3.0, 96, 1.0)), 1.5: (160, 0.5, _kf(1.5, 160, 0.5))}
_KC = {n: (np.nonzero(np.abs(np.fft.fftfreq(n)) * n / (n * h) < 0.6 / (sig))[0], np.nonzero(np.fft.rfftfreq(n) / h < 0.6 / sig)[0]) for sig, (n, h, _) in _LV.items()}
_ST = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1)], float)
def _contrasts(x, y, t, a, pol, W, sig):
    n, h, K2 = _LV[sig]; S = W.shape[0]; N = 2 * n * n
    X = ((x[None] - W[:, :1] * t[None]) / h + n / 2).ravel(); Y = ((y[None] - W[:, 1:] * t[None]) / h + n / 2).ravel()
    i = np.floor(X); j = np.floor(Y); fx = X - i; fy = Y - j; ok = (i >= 0) & (j >= 0) & (i < n - 1) & (j < n - 1)
    off = (np.arange(S)[:, None] * N + pol[None] * n * n).ravel(); ww = np.tile(a, S)
    i = i[ok].astype(int); j = j[ok].astype(int); fx = fx[ok]; fy = fy[ok]; ww = ww[ok]; k = off[ok] + j * n + i; NN = S * N
    gx = 1 - fx; a0 = ww * (1 - fy); a1 = ww * fy
    I = np.bincount(np.concatenate((k, k + 1, k + n, k + n + 1)), np.concatenate((a0 * gx, a0 * fx, a1 * gx, a1 * fx)), NN)
    F = _sf.rfft2(I.reshape(S * 2, n, n)); F = F[:, _KC[n][0], :][:, :, _KC[n][1]]; K2 = K2[_KC[n][0]][:, _KC[n][1]]
    P = np.abs(F); P *= P; P *= K2; return P.reshape(S, -1).sum(1)
def _tap(X, a, b): return np.where(np.abs(X) <= a, 1.0, np.where(np.abs(X) >= b, 0.0, np.cos(0.5 * np.pi * (np.abs(X) - a) / (b - a)) ** 2))
def _win(X, Y, s=_SW): return _tap(X, 0.6 * s, 1.6 * s) * _tap(Y, 0.6 * s, 1.6 * s)
def _refine(x, y, t, pol, w, levels, sw=_SW):
    for sig, h, it, cl in levels:
        cap = 1e9; j = slice(None, None, max(1, int(np.ceil(t.size / cap)))); xa, ya, ta, pa = x[j], y[j], t[j], pol[j]
        for _ in range(it):
            a = _win(xa - w[0] * ta, ya - w[1] * ta, sw); f = _contrasts(xa, ya, ta, a, pa, w[None] + h * _ST, sig)
            c0 = f[0]; gx = (f[1] - f[2]) / (2 * h); gy = (f[3] - f[4]) / (2 * h); hxx = (f[1] + f[2] - 2 * c0) / h ** 2; hyy = (f[3] + f[4] - 2 * c0) / h ** 2
            hxy = (f[5] - c0 - gx * h - gy * h - 0.5 * hxx * h * h - 0.5 * hyy * h * h) / (h * h)
            H = np.array([[hxx, hxy], [hxy, hyy]]); g = np.array([gx, gy]); lam, Q = np.linalg.eigh(H)
            lam = np.minimum(lam, -1e-12 * abs(c0) - 1e-30); s = -(Q @ ((Q.T @ g) / lam)); nr = np.hypot(*s)
            if nr > cl * h: s *= cl * h / nr
            w = w + s
            if nr < 0.05 * h: break
    return w
def estimate(x, y, t, p):
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float); p = np.asarray(p, float)
    if t.size < 20: return 0.0, 0.0
    pol = (p > 0).astype(int); sub = slice(None) if t.size <= 8000 else slice(None, None, int(np.ceil(t.size / 8000)))
    a0 = np.where((np.abs(x) < 40) & (np.abs(y) < 40), np.cos(np.pi * x / 80) ** 2 * np.cos(np.pi * y / 80) ** 2, 0.0); w = _coarse(x[sub], y[sub], t[sub], p[sub], a0[sub])
    w = _refine(x, y, t, pol, w, ((3.0, 40.0, 2, 1.5), (1.5, 20.0, 3, 1.5)))
    return float(w[0]), float(w[1])
