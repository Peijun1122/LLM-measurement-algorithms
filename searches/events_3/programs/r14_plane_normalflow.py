import numpy as np
import scipy.fft as _fft
# r14 (different idea): local space-time planes. In the frame moving with the current velocity, the events of each 4x4 px cell and polarity
# form a plane whose normal gives one normal-flow constraint on the remaining motion; robust (Huber) weighted least squares, re-warp, repeat.
# Uses the r13 start value only. Old header follows.
# Contrast maximisation in a window that moves with the candidate velocity: maximise sum_X W(X)^2 (B*I_w)(X)^2 / sum_k W(X_k)^2,
# I_w = warped event image per polarity, B = band-pass (difference of Gaussians), events tapered near the sensor border.
# Each Newton step uses three event images (weights 1, t, t^2) = exact second-order Taylor model of the warp (gradient and
# Hessian by FFT at once); coarse to fine sigma 2.5 -> 0.7 px. Start: full-window contrast on a velocity grid from 8 time slices.
# r13: 2,1,1,1,2 Newton steps on the five levels (half the time). r11: same maths as r10, faster (scipy FFT, matrix products for the sums).
# r10: finer last level (sigma 0.5 px). r09: same as r08 with TAU=0 (single window), faster (batched FFTs, normaliser from images).
# r08: a second fit with a small window around the centre; the answer slides from the full-window value to the centre value
# when the two disagree (motion inside the patch is uneven), so surroundings that move differently stop pulling the answer.
_N = 64; _C = 32
_KY, _KX = np.meshgrid(2 * np.pi * np.fft.fftfreq(_N), 2 * np.pi * np.fft.rfftfreq(_N), indexing="ij"); _K2 = _KX ** 2 + _KY ** 2
R_FULL = 28.0; R_CEN = 18.0; TAU = 0.0; TAP0 = 26.0; BPH = 4.0; BND = 250.0; PW = 2; NMAX = 10000
SIGS = (2.5, 1.5, 1.0, 0.7, 0.5); SIGS_C = (1.5, 1.0, 0.7); ITS = (2, 1, 1, 1, 2); ENVP = 0.5
_WG = {}
def _wgrid(R):
    if R not in _WG:
        g = (np.arange(_N) - _C) / R; w1 = np.where(np.abs(g) < 1, np.abs(np.cos(0.5 * np.pi * g)) ** PW, 0.0); _WG[R] = np.outer(w1, w1)
    return _WG[R]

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

_WD = {}
def _wderiv(R):
    if ("d", R) not in _WG:
        W2 = _wgrid(R) ** 2; gy, gx = np.gradient(W2); gyy, gyx = np.gradient(gy); gxy, gxx = np.gradient(gx); _WG["d", R] = (W2, gx, gy, gxx, 0.5 * (gxy + gyx), gyy)
        _WD[R] = np.array([gx.ravel(), gy.ravel(), gxx.ravel(), (0.5 * (gxy + gyx)).ravel(), gyy.ravel()])
    return _WG["d", R]
_KK = np.array([1j * _KX, 1j * _KY, -_KX * _KX, -_KX * _KY, -_KY * _KY])

def _model(x, y, t, a, pol, w, G, R):
    X = x - w[0] * t; Y = y - w[1] * t; W2, dx, dy, dxx, dxy, dyy = _wderiv(R)
    Is = [_splat3(X[m], Y[m], t[m], a[m]) for m in pol]; np_ = len(pol)
    F = _fft.rfft2(np.array([I for J in Is for I in J])) * G
    Q = np.empty((np_, 6) + F.shape[1:], complex)
    for q in range(np_):
        Q[q, 0] = F[3 * q]; Q[q, 1:3] = _KK[:2] * F[3 * q + 1]; Q[q, 3:] = _KK[2:] * F[3 * q + 2]
    J = _fft.irfft2(Q, (_N, _N)).reshape(np_, 6, _N * _N); w2 = W2.ravel(); C = 0.0; g = np.zeros(2); H = np.zeros((2, 2))
    for q in range(np_):
        P = J[q, :3]; M = (P * w2) @ P.T; v = J[q] @ (w2 * J[q, 0])   # M: sums of W2*Ji*Jj, v: sums of A*J
        C += M[0, 0]; g += 2 * v[1:3]
        H += 2 * np.array([[M[1, 1] + v[3], M[1, 2] + v[4]], [M[1, 2] + v[4], M[2, 2] + v[5]]])
    I = sum(np.array(J_) for J_ in Is).reshape(3, -1); D = _WD[R]
    S = (w2 @ I[0]) + 1e-9; gS = -(D[0:2] @ I[1]); hh = D[2:5] @ I[2]
    HS = np.array([[hh[0], hh[1]], [hh[1], hh[2]]])
    Rv = C / S; gR = (g - Rv * gS) / S; HR = (H - Rv * HS - np.outer(gR, gS) - np.outer(gS, gR)) / S
    return Rv, gR, HR

_n = 64; _ky, _kx = np.meshgrid(2 * np.pi * np.fft.fftfreq(_n), 2 * np.pi * np.fft.rfftfreq(_n), indexing="ij")
_tp = np.cos(0.5 * np.pi * (np.arange(32) * 2 + 1 - 32) / 33.0) ** 2; _TAP = np.zeros((_n, _n)); _TAP[:32, :32] = np.outer(_tp, _tp)
_ENV = np.fft.irfft2(np.abs(np.fft.rfft2(_TAP)) ** 2, (_n, _n)); _ENV = np.roll(np.roll(_ENV, _n // 2, 0), _n // 2, 1); _ENV = np.maximum(_ENV / _ENV.max(), 0.05)
_VG = np.arange(-600, 601, 15.0); _UX, _UY = np.meshgrid(_VG, _VG, indexing="xy")
def _coarse(x, y, t, p, Tm=0.025, sc=1.0):
    K = 8; dt = 2 * Tm / K; sl = np.clip(((t + Tm) / dt).astype(np.int64), 0, K - 1); G2 = np.exp(-(_kx ** 2 + _ky ** 2) * sc ** 2)
    X = (x + 31.5) / 2; Y = (y + 31.5) / 2; i = np.floor(X); j = np.floor(Y); fx = X - i; fy = Y - j; i = i.astype(np.int64); j = j.astype(np.int64)
    ok = (i >= 0) & (i < 31) & (j >= 0) & (j < 31); tp = np.interp(X, np.arange(32), _tp) * np.interp(Y, np.arange(32), _tp)
    N = _n * _n; k = (j * _n + i) + N * (sl * 2 + (p > 0)); k, tp, fx, fy = k[ok], tp[ok], fx[ok], fy[ok]
    I = np.bincount(np.concatenate([k, k + 1, k + _n, k + _n + 1]), np.concatenate([tp * (1 - fx) * (1 - fy), tp * fx * (1 - fy), tp * (1 - fx) * fy, tp * fx * fy]), 2 * K * N)
    FF = _fft.rfft2(I.reshape(K, 2, _n, _n)); Fs = {(pv, s): FF[s, int(pv)] for pv in (True, False) for s in range(K)}
    E = np.zeros(_UX.shape); env = _ENV ** ENVP
    for L in range(1, K):
        S = sum(np.conj(Fs[pv, s]) * Fs[pv, s + L] for pv in (True, False) for s in range(K - L))
        Cc = _fft.irfft2(S * G2, (_n, _n)); Cc = np.roll(np.roll(Cc, _n // 2, 0), _n // 2, 1) / env
        dx = _UX * L * dt / 2 + _n // 2; dy = _UY * L * dt / 2 + _n // 2; okd = (dx >= 0) & (dx < _n - 1) & (dy >= 0) & (dy < _n - 1)
        dx = np.clip(dx, 0, _n - 1.001); dy = np.clip(dy, 0, _n - 1.001); i0 = dx.astype(int); j0 = dy.astype(int); u = dx - i0; v = dy - j0
        E += np.where(okd, Cc[j0, i0] * (1 - u) * (1 - v) + Cc[j0, i0 + 1] * u * (1 - v) + Cc[j0 + 1, i0] * (1 - u) * v + Cc[j0 + 1, i0 + 1] * u * v, 0.0)
    j, i = np.unravel_index(np.argmax(E), E.shape)
    def par(a, b, c): d = a - 2 * b + c; return 0.0 if d >= 0 else 0.5 * (a - c) / d
    ox = par(E[j, i - 1], E[j, i], E[j, i + 1]) if 0 < i < len(_VG) - 1 else 0.0; oy = par(E[j - 1, i], E[j, i], E[j + 1, i]) if 0 < j < len(_VG) - 1 else 0.0
    return np.array([_VG[i] + 15 * ox, _VG[j] + 15 * oy])

def _stap(c):
    s = np.clip((np.abs(c) - TAP0) / (32.0 - TAP0), 0, 1); return np.cos(0.5 * np.pi * s) ** 2

def _refine(x, y, t, a, pol, w0, sigs, R):
    w = w0.copy()
    for li, sig in enumerate(sigs):
        G = np.exp(-0.5 * _K2 * sig * sig) - np.exp(-0.5 * _K2 * (BPH * sig) ** 2); tr = sig / 0.025
        for it in range(ITS if np.isscalar(ITS) else ITS[li]):
            _, g, H = _model(x, y, t, a, pol, w, G, R)
            lam, V = np.linalg.eigh(0.5 * (H + H.T)); lam = -np.abs(lam) - 1e-12 * np.abs(lam).max() - 1e-300
            s = -(V @ ((V.T @ g) / lam)); nr = np.hypot(*s)
            if nr > tr: s *= tr / nr
            w = w + s; dv = w - w0; nd = np.hypot(*dv)
            if nd > BND: w = w0 + dv * BND / nd
            if nr < 0.3: break
    return w

CS = 4.0; NIT = 12; HUB = 1.0
def _planes(x, y, t, p, w):
    S = 10.0 / 0.025; X = x - w[0] * t; Y = y - w[1] * t; tau = t * S
    ok = (np.abs(X) < R_FULL) & (np.abs(Y) < R_FULL); G = int(2 * R_FULL / CS) + 1
    ix = np.floor((X + R_FULL) / CS).astype(np.int64); iy = np.floor((Y + R_FULL) / CS).astype(np.int64)
    cell = ((iy * G + ix) * 2 + (p > 0))[ok]; Xo, Yo, To = X[ok], Y[ok], tau[ok]; nC = G * G * 2
    n = np.bincount(cell, minlength=nC).astype(float); bs = lambda v: np.bincount(cell, v, nC)
    sx, sy, st = bs(Xo), bs(Yo), bs(To); sxx, sxy, sxt, syy, syt, stt = bs(Xo * Xo), bs(Xo * Yo), bs(Xo * To), bs(Yo * Yo), bs(Yo * To), bs(To * To)
    sel = n >= 6
    if sel.sum() < 3: return None
    nn = n[sel]; mx, my, mt = sx[sel] / nn, sy[sel] / nn, st[sel] / nn; Cm = np.empty((nn.size, 3, 3))
    Cm[:, 0, 0] = sxx[sel] / nn - mx * mx; Cm[:, 1, 1] = syy[sel] / nn - my * my; Cm[:, 2, 2] = stt[sel] / nn - mt * mt
    Cm[:, 0, 1] = Cm[:, 1, 0] = sxy[sel] / nn - mx * my; Cm[:, 0, 2] = Cm[:, 2, 0] = sxt[sel] / nn - mx * mt; Cm[:, 1, 2] = Cm[:, 2, 1] = syt[sel] / nn - my * mt
    lam, vec = np.linalg.eigh(Cm); nv = vec[:, :, 0]; q = (lam[:, 1] - lam[:, 0]) / (lam[:, 1] + 1e-12)
    W = _wgrid(R_FULL)[np.clip(np.round(my).astype(int) + _C, 0, _N - 1), np.clip(np.round(mx).astype(int) + _C, 0, _N - 1)] ** 2
    a = nv[:, :2]; c = nv[:, 2] * S; nr = np.hypot(a[:, 0], a[:, 1]) + 1e-9
    return a / nr[:, None], -c / nr, nn * q * q * W     # constraint: e . delta = r  (normal flow of the residual motion)

def estimate(x, y, t, p):
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float); p = np.asarray(p, float)
    if t.size < 20: return 0.0, 0.0
    k = _keep(t, NMAX); x, y, t, p = x[k], y[k], t[k], p[k]
    w = _coarse(x, y, t, p)
    for it in range(NIT):
        P = _planes(x, y, t, p, w)
        if P is None: break
        e, r, W = P; d = np.zeros(2)
        for j in range(4):   # IRLS with Huber weights on the normal-flow residual (px/s)
            res = r - e @ d; sc = 1.4826 * np.median(np.abs(res)) + 1.0; hw = np.minimum(1.0, HUB * sc / (np.abs(res) + 1e-9)); ww = W * hw
            A = (e * ww[:, None]).T @ e + 1e-6 * np.eye(2) * ww.sum(); d = np.linalg.solve(A, (e * ww[:, None]).T @ r)
        nd = np.hypot(*d); d = d * min(1.0, 100.0 / (nd + 1e-9)); w = w + d
        if nd < 0.05: break
    return float(w[0]), float(w[1])
