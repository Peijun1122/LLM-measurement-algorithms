import numpy as np
# Contrast maximisation with a centre window on the warped (t=0) positions. Global start: low spatial-frequency Fourier contrast over a velocity grid (time-binned, exact phases, polarities separate).
# Refinement: half-pixel splat image, Gaussian smoothing 3 then 1.5 px, exact quadratic fits from 6 evaluations, window weights frozen per step.
_L = 128.0; _K0 = 2 * np.pi / _L
def _coarse(x, y, t, p, a, B=10):
    Tm = 0.025; b = np.clip(((t + Tm) / (2 * Tm) * B).astype(int), 0, B - 1); tb = (np.arange(B) + 0.5) / B * 2 * Tm - Tm
    best = np.zeros(2)
    for M, step, half, sig in ((6, 50.0, 700.0, 5.0), (12, 12.0, 60.0, 2.5)):
        m = np.arange(-M, M + 1); n = np.arange(0, M + 1); kx = _K0 * m; ky = _K0 * n
        Ex = np.exp(-1j * np.outer(kx, x)); Ey = np.exp(-1j * np.outer(ky, y))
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
def _img_contrast(x, y, t, a, pol, u, v, Kf):
    n, h = _NH[Kf.shape[0]]; X = (x - u * t) / h + n / 2; Y = (y - v * t) / h + n / 2; i = np.floor(X); j = np.floor(Y); fx = X - i; fy = Y - j
    ok = (i >= 0) & (j >= 0) & (i < n - 1) & (j < n - 1); i = i[ok].astype(int); j = j[ok].astype(int); fx = fx[ok]; fy = fy[ok]; w = a[ok]; k = (pol[ok] * n + j) * n + i; N = 2 * n * n
    I = np.bincount(k, w * (1 - fx) * (1 - fy), N) + np.bincount(k + 1, w * fx * (1 - fy), N) + np.bincount(k + n, w * (1 - fx) * fy, N) + np.bincount(k + n + 1, w * fx * fy, N)
    F = np.fft.rfft2(I.reshape(2, n, n)) * Kf; P = np.abs(F) ** 2; P[..., 1:-1] *= 2; return P.sum() - P[:, 0, 0].sum()
def _kf(sig, n, h):
    fy = np.fft.fftfreq(n)[:, None]; fx = np.fft.rfftfreq(n)[None, :]; return np.exp(-2 * (np.pi * sig / h) ** 2 * (fx ** 2 + fy ** 2))
_NH = {96: (96, 1.0), 160: (160, 0.5)}
_KF = {3.0: _kf(3.0, 96, 1.0), 1.5: _kf(1.5, 160, 0.5)}
def _win(X, Y, s=14.0): return np.exp(-0.5 * (X * X + Y * Y) / (s * s))
def estimate(x, y, t, p):
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float); p = np.asarray(p, float)
    if t.size < 20: return 0.0, 0.0
    pol = (p > 0).astype(int)
    a0 = np.where((np.abs(x) < 40) & (np.abs(y) < 40), np.cos(np.pi * x / 80) ** 2 * np.cos(np.pi * y / 80) ** 2, 0.0)
    sub = slice(None) if t.size <= 3000 else slice(None, None, int(np.ceil(t.size / 3000)))
    w = _coarse(x[sub], y[sub], t[sub], p[sub], a0[sub])
    for sig, h, it in ((3.0, 40.0, 2), (1.5, 20.0, 3)):
        Kf = _KF[sig]
        for _ in range(it):
            a = _win(x - w[0] * t, y - w[1] * t)
            st = [(0, 0), (h, 0), (-h, 0), (0, h), (0, -h), (h, h)]
            f = np.array([_img_contrast(x, y, t, a, pol, w[0] + du, w[1] + dv, Kf) for du, dv in st])
            c0 = f[0]; gx = (f[1] - f[2]) / (2 * h); gy = (f[3] - f[4]) / (2 * h); hxx = (f[1] + f[2] - 2 * c0) / h ** 2; hyy = (f[3] + f[4] - 2 * c0) / h ** 2
            hxy = (f[5] - c0 - gx * h - gy * h - 0.5 * hxx * h * h - 0.5 * hyy * h * h) / (h * h)
            H = np.array([[hxx, hxy], [hxy, hyy]]); g = np.array([gx, gy]); lam, Q = np.linalg.eigh(H)
            lam = np.minimum(lam, -1e-12 * abs(c0) - 1e-30); s = -(Q @ ((Q.T @ g) / lam)); nr = np.hypot(*s)
            if nr > 1.5 * h: s *= 1.5 * h / nr
            w = w + s
            if nr < 0.05 * h: break
    return float(w[0]), float(w[1])
