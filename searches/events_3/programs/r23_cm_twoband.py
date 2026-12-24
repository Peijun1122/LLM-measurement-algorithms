import numpy as np
import scipy.fft as _fft
# Contrast maximisation in a window that moves with the candidate velocity (so the fixed patch border never enters the fit):
# maximise sum_X W(X)^2 phi(B*I_w)(X) / (sum_k W(X_k)^2)^(p/2), I_w = warped event image per polarity, B = band-pass (DoG),
# phi(J) = (J^2+eps^2)^(p/2); events tapered near the sensor border. Newton steps from three event images (weights 1, t, t^2) =
# exact 2nd-order Taylor model of the warp, gradient and Hessian by FFT. Coarse to fine sigma 2.5 -> 0.5 px with p 2 -> 1.5.
# Start: full-window contrast on a velocity grid from 8 time slices (all lags by FFT cross-correlation).
# r22: all events up to 30000; returns 0 when the events span under 2 ms.
# r20: up to 20000 events (was 10000); all levels on the 1-px grid (a half-pixel grid for the finest levels, r19, was worse).
# r23: at sigma < 0.9 the kernel adds a second band-pass at twice the scale (more spatial frequencies per fit).
R_FULL = 28.0; TAP0 = 26.0; BPH = 4.0; BND = 250.0; NMAX = 30000; EPSF = 0.3; ENVP = 0.5
SIGS = (2.5, 1.5, 1.0, 0.7, 0.5); ITS = (2, 1, 1, 1, 2); PPS = (2.0, 1.75, 1.5, 1.5, 1.5); SCL = (1, 1, 1, 1, 1)
_GR = {}
def _grid(sc):
    if sc not in _GR:
        n = 64 * sc; ky, kx = np.meshgrid(2 * np.pi * np.fft.fftfreq(n), 2 * np.pi * np.fft.rfftfreq(n), indexing="ij")
        _GR[sc] = dict(n=n, c=n // 2, kx=kx, ky=ky, k2=kx * kx + ky * ky, kk=np.array([1j * kx, 1j * ky, -kx * kx, -kx * ky, -ky * ky]))
    return _GR[sc]
_WG = {}
def _win(R, sc):
    if (R, sc) not in _WG:
        g = _grid(sc); u = (np.arange(g["n"]) - g["c"]) / (R * sc); w1 = np.where(np.abs(u) < 1, np.cos(0.5 * np.pi * u) ** 2, 0.0)
        W2 = np.outer(w1, w1) ** 2; gy, gx = np.gradient(W2); gyy, gyx = np.gradient(gy); gxy, gxx = np.gradient(gx)
        _WG[R, sc] = (W2.ravel(), np.array([gx.ravel(), gy.ravel(), gxx.ravel(), (0.5 * (gxy + gyx)).ravel(), gyy.ravel()]))
    return _WG[R, sc]

def _keep(t, n_max):
    if t.size <= n_max: return np.ones(t.size, bool)
    h = (np.round(t * 1e6).astype(np.int64) * 2654435761) % 4294967296
    return h < n_max / t.size * 4294967296.0

def _splat3(X, Y, t, a, g):
    n, c = g["n"], g["c"]; ok = (np.abs(X) < c - 1.5) & (np.abs(Y) < c - 1.5); X, Y, t, a = X[ok], Y[ok], t[ok], a[ok]
    i = np.floor(X); j = np.floor(Y); fx = X - i; fy = Y - j; k = ((j.astype(np.int64) + c) * n + i.astype(np.int64) + c); N = n * n
    kk = np.concatenate([k, k + 1, k + n, k + n + 1]); ww = np.concatenate([a * (1 - fx) * (1 - fy), a * fx * (1 - fy), a * (1 - fx) * fy, a * fx * fy]); tt = np.concatenate([t, t, t, t])
    return [np.bincount(kk, ww, N), np.bincount(kk, ww * tt, N), np.bincount(kk, ww * tt * tt, N)]

def _model(x, y, t, a, pol, w, sig, R, PP, sc):
    g_ = _grid(sc); n = g_["n"]; w2, D = _win(R, sc); X = sc * (x - w[0] * t); Y = sc * (y - w[1] * t); ts = sc * t   # X = sc*x - w*(sc*t)
    G = np.exp(-0.5 * g_["k2"] * (sc * sig) ** 2) - np.exp(-0.5 * g_["k2"] * (sc * BPH * sig) ** 2)
    if sig < 0.9: G = G + 0.5 * (np.exp(-0.5 * g_["k2"] * (sc * 2 * sig) ** 2) - np.exp(-0.5 * g_["k2"] * (sc * BPH * 2 * sig) ** 2))
    Is = [_splat3(X[m], Y[m], ts[m], a[m], g_) for m in pol]; np_ = len(pol)
    F = _fft.rfft2(np.array([I for J in Is for I in J]).reshape(-1, n, n)) * G; KK = g_["kk"]
    Q = np.empty((np_, 6) + F.shape[1:], complex)
    for q in range(np_):
        Q[q, 0] = F[3 * q]; Q[q, 1:3] = KK[:2] * F[3 * q + 1]; Q[q, 3:] = KK[2:] * F[3 * q + 2]
    J = _fft.irfft2(Q, (n, n)).reshape(np_, 6, n * n); C = 0.0; g = np.zeros(2); H = np.zeros((2, 2))
    for q in range(np_):
        J0 = J[q, 0]; e2 = EPSF ** 2 * (np.sum(w2 * J0 * J0) / (np.sum(w2) + 1e-12) + 1e-30); u = J0 * J0 + e2
        if PP == 2.0: ph = u; d1 = 2 * J0; d2 = 2.0
        elif PP == 1.5: r = np.sqrt(u); r4 = np.sqrt(r); ph = r * r4; d1 = 1.5 * J0 / r4; d2 = 1.5 * (0.5 * J0 * J0 + e2) / (u * r4)
        else: ph = u ** (PP / 2); d1 = PP * J0 * u ** (PP / 2 - 1); d2 = PP * u ** (PP / 2 - 2) * ((PP - 1) * J0 * J0 + e2)
        P = J[q, 1:3]; M = (P * (w2 * d2)) @ P.T; v = J[q, 1:] @ (w2 * d1)
        C += w2 @ ph; g += v[0:2]; H += np.array([[M[0, 0] + v[2], M[0, 1] + v[3]], [M[0, 1] + v[3], M[1, 1] + v[4]]])
    I = sum(np.array(J_) for J_ in Is)
    S = (w2 @ I[0]) + 1e-9; gS = -(D[0:2] @ I[1]); hh = D[2:5] @ I[2]; HS = np.array([[hh[0], hh[1]], [hh[1], hh[2]]]); ex = PP / 2
    gL = g / C - ex * gS / S; HL = H / C - np.outer(g, g) / C ** 2 - ex * (HS / S - np.outer(gS, gS) / S ** 2)
    Rv = C / S ** ex; return Rv, Rv * gL, Rv * (HL + np.outer(gL, gL))

_n = 64; _ky, _kx = np.meshgrid(2 * np.pi * np.fft.fftfreq(_n), 2 * np.pi * np.fft.rfftfreq(_n), indexing="ij")
_tp = np.cos(0.5 * np.pi * (np.arange(32) * 2 + 1 - 32) / 33.0) ** 2; _TAP = np.zeros((_n, _n)); _TAP[:32, :32] = np.outer(_tp, _tp)
_ENV = np.fft.irfft2(np.abs(np.fft.rfft2(_TAP)) ** 2, (_n, _n)); _ENV = np.roll(np.roll(_ENV, _n // 2, 0), _n // 2, 1); _ENV = np.maximum(_ENV / _ENV.max(), 0.05)
_VG = np.arange(-600, 601, 15.0); _UX, _UY = np.meshgrid(_VG, _VG, indexing="xy"); _LAGS = {}
for _L in range(1, 8):
    _dx = _UX.ravel() * _L * 0.00625 / 2 + _n // 2; _dy = _UY.ravel() * _L * 0.00625 / 2 + _n // 2; _ok = ((_dx >= 0) & (_dx < _n - 1) & (_dy >= 0) & (_dy < _n - 1)).astype(float)
    _dx = np.clip(_dx, 0, _n - 1.001); _dy = np.clip(_dy, 0, _n - 1.001); _i0 = _dx.astype(int); _j0 = _dy.astype(int); _u = _dx - _i0; _v = _dy - _j0
    _LAGS[_L] = (_j0 * _n + _i0, (1 - _u) * (1 - _v) * _ok, _u * (1 - _v) * _ok, (1 - _u) * _v * _ok, _u * _v * _ok)
def _coarse(x, y, t, p, Tm=0.025, sc=1.0):
    K = 8; dt = 2 * Tm / K; sl = np.clip(((t + Tm) / dt).astype(np.int64), 0, K - 1); G2 = np.exp(-(_kx ** 2 + _ky ** 2) * sc ** 2)
    X = (x + 31.5) / 2; Y = (y + 31.5) / 2; i = np.floor(X); j = np.floor(Y); fx = X - i; fy = Y - j; i = i.astype(np.int64); j = j.astype(np.int64)
    ok = (i >= 0) & (i < 31) & (j >= 0) & (j < 31); tp = np.interp(X, np.arange(32), _tp) * np.interp(Y, np.arange(32), _tp)
    N = _n * _n; k = (j * _n + i) + N * (sl * 2 + (p > 0)); k, tp, fx, fy = k[ok], tp[ok], fx[ok], fy[ok]
    I = np.bincount(np.concatenate([k, k + 1, k + _n, k + _n + 1]), np.concatenate([tp * (1 - fx) * (1 - fy), tp * fx * (1 - fy), tp * (1 - fx) * fy, tp * fx * fy]), 2 * K * N)
    FF = _fft.rfft2(I.reshape(K, 2, _n, _n)); E = np.zeros(_UX.size); env = (_ENV ** ENVP).ravel()
    for L in range(1, K):
        S = sum(np.conj(FF[s, q]) * FF[s + L, q] for q in (0, 1) for s in range(K - L))
        Cc = np.roll(np.roll(_fft.irfft2(S * G2, (_n, _n)), _n // 2, 0), _n // 2, 1).ravel() / env
        i00, w00, w10, w01, w11 = _LAGS[L]; E += Cc[i00] * w00 + Cc[i00 + 1] * w10 + Cc[i00 + _n] * w01 + Cc[i00 + _n + 1] * w11
    E = E.reshape(_UX.shape); j, i = np.unravel_index(np.argmax(E), E.shape)
    def par(a, b, c): d = a - 2 * b + c; return 0.0 if d >= 0 else 0.5 * (a - c) / d
    ox = par(E[j, i - 1], E[j, i], E[j, i + 1]) if 0 < i < len(_VG) - 1 else 0.0; oy = par(E[j - 1, i], E[j, i], E[j + 1, i]) if 0 < j < len(_VG) - 1 else 0.0
    return np.array([_VG[i] + 15 * ox, _VG[j] + 15 * oy])

def _stap(c):
    s = np.clip((np.abs(c) - TAP0) / (32.0 - TAP0), 0, 1); return np.cos(0.5 * np.pi * s) ** 2

def _refine(x, y, t, a, pol, w0, R):
    w = w0.copy()
    for li, sig in enumerate(SIGS):
        tr = sig / 0.025
        for it in range(ITS[li]):
            _, g, H = _model(x, y, t, a, pol, w, sig, R, PPS[li], SCL[li])
            lam, V = np.linalg.eigh(0.5 * (H + H.T)); lam = -np.abs(lam) - 1e-12 * np.abs(lam).max() - 1e-300
            s = -(V @ ((V.T @ g) / lam)); nr = np.hypot(*s)
            if nr > tr: s *= tr / nr
            w = w + s; dv = w - w0; nd = np.hypot(*dv)
            if nd > BND: w = w0 + dv * BND / nd
            if nr < 0.3: break
    return w

def estimate(x, y, t, p):
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float); p = np.asarray(p, float)
    if t.size < 20 or np.ptp(t) < 0.002: return 0.0, 0.0   # no time spread: velocity not observable
    k = _keep(t, NMAX); x, y, t, p = x[k], y[k], t[k], p[k]; pol = (p > 0, p <= 0); a = _stap(x) * _stap(y)
    w = _refine(x, y, t, a, pol, _coarse(x, y, t, p), R_FULL)
    return float(w[0]), float(w[1])
