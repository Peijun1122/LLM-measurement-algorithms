import numpy as np
import scipy.fft as _fft
# Contrast maximisation in a window that moves with the candidate velocity: maximise sum_X W(X)^2 (B*I_w)(X)^2 / sum_k W(X_k)^2,
# I_w = warped event image per polarity, B = band-pass (difference of Gaussians), events tapered near the sensor border.
# Each Newton step uses three event images (weights 1, t, t^2) = exact second-order Taylor model of the warp (gradient and
# Hessian by FFT at once); coarse to fine sigma 2.5 -> 0.7 px. Start: full-window contrast on a velocity grid from 8 time slices.
# r18: r17 made faster (closed forms for p = 2 and 1.5).
# r17: power p per level 2 -> 1.75 -> 1.5 (coarse levels pick the basin like plain contrast; p<2 at fine levels stops one dense structure from dominating). Single start.
# r15: objective sum W^2 phi(J) with phi = (J^2+eps^2)^(p/2), p<2 so no single dense structure dominates.
# r13: 2,1,1,1,2 Newton steps on the five levels (half the time). r11: same maths as r10, faster (scipy FFT, matrix products for the sums).
# r10: finer last level (sigma 0.5 px). r09: same as r08 with TAU=0 (single window), faster (batched FFTs, normaliser from images).
# r08: a second fit with a small window around the centre; the answer slides from the full-window value to the centre value
# when the two disagree (motion inside the patch is uneven), so surroundings that move differently stop pulling the answer.
_N = 64; _C = 32
_KY, _KX = np.meshgrid(2 * np.pi * np.fft.fftfreq(_N), 2 * np.pi * np.fft.rfftfreq(_N), indexing="ij"); _K2 = _KX ** 2 + _KY ** 2
R_FULL = 28.0; R_CEN = 18.0; TAU = 0.0; TAP0 = 26.0; BPH = 4.0; BND = 250.0; PW = 2; NMAX = 10000
SIGS = (2.5, 1.5, 1.0, 0.7, 0.5); SIGS_C = (1.5, 1.0, 0.7); ITS = (2, 1, 1, 1, 2); PP = 1.5; PPS = (2.0, 1.75, 1.5, 1.5, 1.5); EPSF = 0.3; NCAND = 1; ENVP = 0.5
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
        J0 = J[q, 0]; e2 = EPSF ** 2 * (np.sum(w2 * J0 * J0) / (np.sum(w2) + 1e-12) + 1e-30)
        u = J0 * J0 + e2
        if PP == 2.0: ph = u; d1 = 2 * J0; d2 = 2.0
        elif PP == 1.5: r = np.sqrt(u); r4 = np.sqrt(r); ph = r * r4; d1 = 1.5 * J0 / r4; d2 = 1.5 * (0.5 * J0 * J0 + e2) / (u * r4)
        else: ph = u ** (PP / 2); d1 = PP * J0 * u ** (PP / 2 - 1); d2 = PP * u ** (PP / 2 - 2) * ((PP - 1) * J0 * J0 + e2)
        P = J[q, 1:3]; M = (P * (w2 * d2)) @ P.T; v = J[q, 1:] @ (w2 * d1)
        C += w2 @ ph; g += v[0:2]
        H += np.array([[M[0, 0] + v[2], M[0, 1] + v[3]], [M[0, 1] + v[3], M[1, 1] + v[4]]])
    I = sum(np.array(J_) for J_ in Is).reshape(3, -1); D = _WD[R]
    S = (w2 @ I[0]) + 1e-9; gS = -(D[0:2] @ I[1]); hh = D[2:5] @ I[2]
    HS = np.array([[hh[0], hh[1]], [hh[1], hh[2]]]); ex = PP / 2
    gL = g / C - ex * gS / S; HL = H / C - np.outer(g, g) / C ** 2 - ex * (HS / S - np.outer(gS, gS) / S ** 2)
    Rv = C / S ** ex; return Rv, Rv * gL, Rv * (HL + np.outer(gL, gL))

_n = 64; _ky, _kx = np.meshgrid(2 * np.pi * np.fft.fftfreq(_n), 2 * np.pi * np.fft.rfftfreq(_n), indexing="ij")
_tp = np.cos(0.5 * np.pi * (np.arange(32) * 2 + 1 - 32) / 33.0) ** 2; _TAP = np.zeros((_n, _n)); _TAP[:32, :32] = np.outer(_tp, _tp)
_ENV = np.fft.irfft2(np.abs(np.fft.rfft2(_TAP)) ** 2, (_n, _n)); _ENV = np.roll(np.roll(_ENV, _n // 2, 0), _n // 2, 1); _ENV = np.maximum(_ENV / _ENV.max(), 0.05)
_VG = np.arange(-600, 601, 15.0); _UX, _UY = np.meshgrid(_VG, _VG, indexing="xy")
_LAGS = {}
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
    FF = _fft.rfft2(I.reshape(K, 2, _n, _n)); Fs = {(pv, s): FF[s, int(pv)] for pv in (True, False) for s in range(K)}
    E = np.zeros(_UX.size); env = (_ENV ** ENVP).ravel()
    for L in range(1, K):
        S = sum(np.conj(Fs[pv, s]) * Fs[pv, s + L] for pv in (True, False) for s in range(K - L))
        Cc = np.roll(np.roll(_fft.irfft2(S * G2, (_n, _n)), _n // 2, 0), _n // 2, 1).ravel() / env
        i00, w00, w10, w01, w11 = _LAGS[L]
        E += Cc[i00] * w00 + Cc[i00 + 1] * w10 + Cc[i00 + _n] * w01 + Cc[i00 + _n + 1] * w11
    E = E.reshape(_UX.shape)
    if NCAND > 1:
        Mx = E.copy()
        for ax in (0, 1):
            Mx = np.maximum(Mx, np.maximum(np.roll(Mx, 1, ax), np.roll(Mx, -1, ax)))
        pk = np.argwhere((E >= Mx) & (E > -np.inf)); pk = pk[np.argsort(-E[pk[:, 0], pk[:, 1]])][:NCAND + 3]
        _coarse.peaks = [np.array([_VG[b], _VG[a]]) for a, b in pk]
    j, i = np.unravel_index(np.argmax(E), E.shape)
    def par(a, b, c): d = a - 2 * b + c; return 0.0 if d >= 0 else 0.5 * (a - c) / d
    ox = par(E[j, i - 1], E[j, i], E[j, i + 1]) if 0 < i < len(_VG) - 1 else 0.0; oy = par(E[j - 1, i], E[j, i], E[j + 1, i]) if 0 < j < len(_VG) - 1 else 0.0
    return np.array([_VG[i] + 15 * ox, _VG[j] + 15 * oy])

def _stap(c):
    s = np.clip((np.abs(c) - TAP0) / (32.0 - TAP0), 0, 1); return np.cos(0.5 * np.pi * s) ** 2

def _refine(x, y, t, a, pol, w0, sigs, R, its=None):
    its = ITS if its is None else its
    w = w0.copy()
    global PP
    for li, sig in enumerate(sigs):
        PP = PPS[li + len(SIGS) - len(sigs)]
        G = np.exp(-0.5 * _K2 * sig * sig) - np.exp(-0.5 * _K2 * (BPH * sig) ** 2); tr = sig / 0.025
        for it in range(its if np.isscalar(its) else its[li]):
            _, g, H = _model(x, y, t, a, pol, w, G, R)
            lam, V = np.linalg.eigh(0.5 * (H + H.T)); lam = -np.abs(lam) - 1e-12 * np.abs(lam).max() - 1e-300
            s = -(V @ ((V.T @ g) / lam)); nr = np.hypot(*s)
            if nr > tr: s *= tr / nr
            w = w + s; dv = w - w0; nd = np.hypot(*dv)
            if nd > BND: w = w0 + dv * BND / nd
            if nr < 0.3: break
    return w

def estimate(x, y, t, p):
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float); p = np.asarray(p, float)
    if t.size < 20: return 0.0, 0.0
    k = _keep(t, NMAX); x, y, t, p = x[k], y[k], t[k], p[k]; pol = (p > 0, p <= 0); a = _stap(x) * _stap(y)
    w0 = _coarse(x, y, t, p); starts = [w0]
    if NCAND > 1:
        for c in _coarse.peaks[1:]:
            if len(starts) < NCAND and min(np.hypot(*(c - s_)) for s_ in starts) > 40: starts.append(c)
    if len(starts) > 1:
        G1 = np.exp(-0.5 * _K2 * SIGS[1] ** 2) - np.exp(-0.5 * _K2 * (BPH * SIGS[1]) ** 2); best = None
        for s_ in starts:
            w1 = _refine(x, y, t, a, pol, s_, SIGS[:2], R_FULL, ITS[:2]); r1 = _model(x, y, t, a, pol, w1, G1, R_FULL)[0]
            if best is None or r1 > best[0]: best = (r1, w1, s_)
        wf = _refine(x, y, t, a, pol, best[1], SIGS[2:], R_FULL, ITS[2:])
    else: wf = _refine(x, y, t, a, pol, w0, SIGS, R_FULL)
    if TAU <= 0: return float(wf[0]), float(wf[1])
    wc = _refine(x, y, t, a, pol, wf, SIGS_C, R_CEN)
    d2 = np.sum((wc - wf) ** 2); b = TAU ** 2 / (TAU ** 2 + d2); w = wc + b * (wf - wc)
    return float(w[0]), float(w[1])
