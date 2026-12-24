import numpy as np
import scipy.fft as _sf
# Contrast maximisation of warped events inside a square flat-top centre window (flat to _A px, cos^2 taper to zero at _B px, on the warped t=0 positions).
# Global start: low spatial-frequency Fourier contrast on a velocity grid (time-binned, polarities separate). Refinement: bilinear splat on fine grids,
# Gaussian smoothing 3 -> 1.5 -> 1.0 -> 0.75 px, exact quadratic fit from 6 contrast evaluations per step, window weights frozen per step;
# only events with non-zero window weight are splatted, so grids cover just the window.
_DAMP = 0.05; _A = 7.2; _B = 19.2; _N0 = 800; _KMAX = 1.7
# Smooth pipeline: window size adapts continuously (enlarged up to 1.7x until it holds _N0 weighted events); the coarse optimum is interpolated below the
# 12 px/s grid; Newton steps are damped (Levenberg, 5% of the largest curvature) so weakly constrained directions move smoothly instead of jumping.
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
        i, j = np.unravel_index(C.argmax(), C.shape); i = min(max(i, 1), g.size - 2); j = min(max(j, 1), g.size - 2); best = np.array([U[i], V[j]])
        if M > 6:
            Z = C[i - 1:i + 2, j - 1:j + 2]; gx = (Z[2, 1] - Z[0, 1]) / 2; gy = (Z[1, 2] - Z[1, 0]) / 2; hxx = Z[2, 1] + Z[0, 1] - 2 * Z[1, 1]; hyy = Z[1, 2] + Z[1, 0] - 2 * Z[1, 1]
            hxy = (Z[2, 2] + Z[0, 0] - Z[2, 0] - Z[0, 2]) / 4; H = np.array([[hxx, hxy], [hxy, hyy]]); lam, Q = np.linalg.eigh(H); lam = np.minimum(lam, -0.05 * np.abs(lam).max() - 1e-30)
            d = -(Q @ ((Q.T @ np.array([gx, gy])) / lam)); best = best + step * np.clip(d, -1, 1)
    return best
def _kf(sig, n, h):
    fy = np.fft.fftfreq(n)[:, None]; fx = np.fft.rfftfreq(n)[None, :]; K = np.exp(-4 * (np.pi * sig / h) ** 2 * (fx ** 2 + fy ** 2)); K[:, 1:-1] *= 2; K[0, 0] = 0
    r = np.nonzero(np.abs(np.fft.fftfreq(n)) / h < 0.6 / sig)[0]; c = np.nonzero(np.fft.rfftfreq(n) / h < 0.6 / sig)[0]; return n, h, K[r][:, c], r, c
_H = {3.0: 1.0, 1.5: 0.5, 1.0: 0.5, 0.75: 1 / 3}; _KC = {}
def _lv(sig, half):
    h = _H[sig]; n = int(np.ceil((2 * half + 3 * sig + 2) / h / 8)) * 8; key = (sig, n)
    if key not in _KC: _KC[key] = _kf(sig, n, h)
    return _KC[key]
_ST = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1)], float)
def _tap(X, k):
    Z = np.abs(X); A = _A * k; B = _B * k; return np.where(Z <= A, 1.0, np.where(Z >= B, 0.0, np.cos(0.5 * np.pi * (Z - A) / (B - A)) ** 2))
def _win(X, Y, k=1.0): return _tap(X, k) * _tap(Y, k)
def _contrasts(x, y, t, a, pol, W, sig, half):
    n, h, K2, r, c = _lv(sig, half); S = W.shape[0]; N = 2 * n * n
    X = ((x[None] - W[:, :1] * t[None]) / h + n / 2).ravel(); Y = ((y[None] - W[:, 1:] * t[None]) / h + n / 2).ravel()
    i = np.floor(X); j = np.floor(Y); fx = X - i; fy = Y - j; ok = (i >= 0) & (j >= 0) & (i < n - 1) & (j < n - 1)
    off = (np.arange(S)[:, None] * N + pol[None] * n * n).ravel(); ww = np.tile(a, S)
    i = i[ok].astype(int); j = j[ok].astype(int); fx = fx[ok]; fy = fy[ok]; ww = ww[ok]; k = off[ok] + j * n + i
    gx = 1 - fx; a0 = ww * (1 - fy); a1 = ww * fy
    I = np.bincount(np.concatenate((k, k + 1, k + n, k + n + 1)), np.concatenate((a0 * gx, a0 * fx, a1 * gx, a1 * fx)), S * N)
    F = _sf.rfft2(I.reshape(S * 2, n, n)); F = F[:, r, :][:, :, c]; P = np.abs(F); P *= P; P *= K2; return P.reshape(S, -1).sum(1)
def _refine(x, y, t, pol, w, levels, ks=1.0):
    for sig, h, it, cl in levels:
        for _ in range(it):
            a = _win(x - w[0] * t, y - w[1] * t, ks); k = np.nonzero(a > 0)[0]
            if k.size < 10: return w
            cap = 4000 if sig >= 1.5 else 9000
            if k.size > cap: k = k[::int(np.ceil(k.size / cap))]
            f = _contrasts(x[k], y[k], t[k], a[k], pol[k], w[None] + h * _ST, sig, _B * ks + 1.0)
            c0 = f[0]; gx = (f[1] - f[2]) / (2 * h); gy = (f[3] - f[4]) / (2 * h); hxx = (f[1] + f[2] - 2 * c0) / h ** 2; hyy = (f[3] + f[4] - 2 * c0) / h ** 2
            hxy = (f[5] - c0 - gx * h - gy * h - 0.5 * hxx * h * h - 0.5 * hyy * h * h) / (h * h)
            H = np.array([[hxx, hxy], [hxy, hyy]]); g = np.array([gx, gy]); lam, Q = np.linalg.eigh(H)
            lam = np.minimum(lam, 0) - _DAMP * np.abs(lam).max() - 1e-30; s = -(Q @ ((Q.T @ g) / lam)); nr = np.hypot(*s)
            if nr > cl * h: s *= cl * h / nr
            w = w + s
            if nr < 0.05 * h: break
    return w
_LEVELS = ((3.0, 40.0, 2, 1.5), (1.5, 20.0, 3, 1.5), (1.0, 15.0, 2, 1.5), (0.75, 10.0, 2, 1.5))
def _scale(x, y, t, w):
    X = x - w[0] * t; Y = y - w[1] * t; ks = 1.0; c = _win(X, Y, ks).sum()
    while ks < _KMAX and c < _N0:
        k2 = min(ks * 1.15, _KMAX); c2 = _win(X, Y, k2).sum()
        if c2 >= _N0: return ks + (k2 - ks) * (_N0 - c) / max(c2 - c, 1e-9)
        ks, c = k2, c2
    return ks
def estimate(x, y, t, p):
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float); p = np.asarray(p, float)
    if t.size < 20: return 0.0, 0.0
    pol = (p > 0).astype(int); sub = slice(None) if t.size <= 5000 else slice(None, None, int(np.ceil(t.size / 5000)))
    a0 = np.where((np.abs(x) < 40) & (np.abs(y) < 40), np.cos(np.pi * x / 80) ** 2 * np.cos(np.pi * y / 80) ** 2, 0.0); w = _coarse(x[sub], y[sub], t[sub], p[sub], a0[sub])
    w = _refine(x, y, t, pol, w, _LEVELS, _scale(x, y, t, w))
    return float(w[0]), float(w[1])
