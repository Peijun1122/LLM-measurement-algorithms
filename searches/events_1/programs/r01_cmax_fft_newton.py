import numpy as np
# Contrast maximisation (per-polarity Gaussian-smoothed image of warped events) solved by exact Fourier-domain gradient/Hessian Newton steps on a full FFT grid,
# initialised by early/late cross-correlation, coarse-to-fine smoothing; events weighted by a centre window evaluated at their warped (t=0) position.
_N = 96
_k = 2.0 * np.pi * np.fft.fftfreq(_N); _kr = 2.0 * np.pi * np.fft.rfftfreq(_N)
_KX = np.broadcast_to(_k[None, :], (_N, _N)); _KY = np.broadcast_to(_k[:, None], (_N, _N)); _K2 = _KX ** 2 + _KY ** 2
_RX = np.broadcast_to(_kr[None, :], (_N, _kr.size)); _RY = np.broadcast_to(_k[:, None], (_N, _kr.size)); _RW = np.ones(_kr.size) * 2.0; _RW[0] = 1.0; _RW[-1] = 1.0; _RK2 = _RX ** 2 + _RY ** 2
_R = 18.0


def _splat(X, Y, W):
    a = X + _N / 2; b = Y + _N / 2; i = np.floor(a); j = np.floor(b); fa = a - i; fb = b - j
    ok = (i >= 0) & (j >= 0) & (i < _N - 1) & (j < _N - 1); i = i[ok].astype(np.int64); j = j[ok].astype(np.int64); fa = fa[ok]; fb = fb[ok]
    k = j * _N + i; c = [(1 - fa) * (1 - fb), fa * (1 - fb), (1 - fa) * fb, fa * fb]; out = []
    for w in W:
        w = w[ok]; out.append((np.bincount(k, c[0] * w, _N * _N) + np.bincount(k + 1, c[1] * w, _N * _N) + np.bincount(k + _N, c[2] * w, _N * _N) + np.bincount(k + _N + 1, c[3] * w, _N * _N)).reshape(_N, _N))
    return out


def _init(x, y, t):
    e = t < 0; l = ~e
    if e.sum() < 5 or l.sum() < 5: return 0.0, 0.0
    A, B = _splat(x[e], y[e], [np.ones(e.sum())])[0], _splat(x[l], y[l], [np.ones(l.sum())])[0]
    G = np.exp(-0.5 * _K2 * 4.0); C = np.fft.ifft2(np.fft.fft2(B) * np.conj(np.fft.fft2(A)) * G).real
    m = 18; C = np.fft.fftshift(C)[_N // 2 - m:_N // 2 + m + 1, _N // 2 - m:_N // 2 + m + 1]
    j, i = np.unravel_index(np.argmax(C), C.shape); dt = t[l].mean() - t[e].mean()
    return (i - m) / dt, (j - m) / dt


def estimate(x, y, t, p):
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float)
    if t.size < 16: return 0.0, 0.0
    u, v = _init(x, y, t); Tm = np.abs(t).max() + 1e-9; pos = p > 0
    for sig, it in ((4.0, 2), (2.0, 2), (1.2, 2)):
        G = np.exp(-_RK2 * sig * sig) * _RW  # |gaussian|^2 in Fourier, rfft column weights
        for _ in range(it):
            X = x - u * t; Y = y - v * t; w = np.exp(-0.5 * (X * X + Y * Y) / _R ** 2)
            g = np.zeros(2); H = np.zeros((2, 2))
            for m in (pos, ~pos):
                if m.sum() < 3: continue
                A, B, C = [np.fft.rfft2(I) for I in _splat(X[m], Y[m], [w[m], w[m] * t[m], w[m] * t[m] ** 2])]
                cAB = np.imag(np.conj(A) * B) * G; Q = (np.abs(B) ** 2 - np.real(np.conj(A) * C)) * G
                # S=sum w e^{-ik x'}, dS/du = i kx B  => dF/du = 2 Re sum G conj(A) i kx B = -2 sum G kx Im(conj(A) B)
                g += -2.0 * np.array([np.sum(cAB * _RX), np.sum(cAB * _RY)])
                H += 2.0 * np.array([[np.sum(Q * _RX * _RX), np.sum(Q * _RX * _RY)], [np.sum(Q * _RX * _RY), np.sum(Q * _RY * _RY)]])
            lam, V = np.linalg.eigh(H)
            lam = -np.maximum(np.abs(lam), 1e-6 * np.abs(lam).max() + 1e-300)
            s = -(V @ ((V.T @ g) / lam)); n = np.hypot(*s); s = s * min(1.0, (sig / Tm) / (n + 1e-12))
            u += s[0]; v += s[1]
    return float(u), float(v)
