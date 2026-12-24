import numpy as np
import scipy.fft as _sf
# Contrast maximisation of warped events inside a square flat-top centre window (flat to _A px, cos^2 taper to zero at _B px, on the warped t=0 positions).
# Global start: sum over all pairs of time-slice event images (8 slices, polarities separate, 2 px smoothing) of their cross-correlation sampled at w*(t_j - t_i), on a 20 px/s grid with sub-grid interpolation. Refinement: bilinear splat on
# Gaussian smoothing 3 -> 1.5 -> 1.0 -> 0.75 px, exact quadratic fit from 6 contrast evaluations per step, window weights frozen per step;
# only events with non-zero window weight are splatted, so grids cover just the window.
_KAP = 19550.0; _D1 = 1.5; _DAMP = 0.05; _A = 7.2; _B = 19.2; _N0 = 1500; _KMAX = 1.7
# Smooth pipeline: window size adapts continuously (enlarged up to 1.7x until it holds _N0 weighted events); the coarse optimum is interpolated below the
# 12 px/s grid; Newton steps are damped (Levenberg, 5% of the largest curvature) so weakly constrained directions move smoothly instead of jumping.
# Lepski-style scale choice: when the window was enlarged, the centre-only (1x) estimate is also computed; if the two differ by more than 2 (to 4) sandwich standard errors
# of the centre estimate (H^-1 sum g g^T H^-1, scaled once by a split-half calibration), the answer moves smoothly to the centre-only estimate.
# r20: window grows until 1500 weighted events (r18 used 800); the centre-only check keeps the full walk from the 1.5 px level.
# r21: start search on 2 px cells (4x smaller FFTs); centre-only check refines at 1.5 then 0.75 px (skips 1.0).
# r24: = r21 with a cheaper start search (7 slices, 30 px/s grid); everything else unchanged.
# r25: Lepski switch starts at 1.5 sandwich standard errors (full switch at 3).
# r26: start search splats bilinearly on 2 px cells and finishes with damped Newton steps on the continuous slice-correlation objective (smooth start).
# r27: Newton loops stop at 10% of the step size; the centre-only check runs only when the window grew by more than 5%.
_L = 128.0; _K0 = 2 * np.pi / _L
def _pw(z, M):
    P = np.empty((M + 1, z.size), complex); P[0] = 1.0; P[1:] = np.cumprod(np.broadcast_to(z, (M, z.size)), axis=0); return P
_NB = 7; _NG = 48; _PX = 2.0
def _coarse(x, y, t, p, a):
    # pairwise cross-correlation of time-slice images: C(w) = sum over slice pairs of <I_b, I_b' shifted by w (t_b' - t_b)>, polarities separate;
    # bilinear splat on 2 px cells, grid search, then damped Newton on the continuous C(w) so the start is a smooth function of the data
    b = np.clip(((t + 0.025) / 0.05 * _NB).astype(int), 0, _NB - 1); tb = np.bincount(b, t, _NB) / np.maximum(np.bincount(b, minlength=_NB), 1)
    X = np.clip(x / _PX + _NG // 2, 0, _NG - 1.001); Y = np.clip(y / _PX + _NG // 2, 0, _NG - 1.001); i0 = np.floor(X).astype(int); j0 = np.floor(Y).astype(int); fx = X - i0; fy = Y - j0
    k = (((p > 0).astype(int) * _NB + b) * _NG + j0) * _NG + i0; N = 2 * _NB * _NG * _NG
    I = (np.bincount(k, a * (1 - fx) * (1 - fy), N) + np.bincount(k + 1, a * fx * (1 - fy), N) + np.bincount(k + _NG, a * (1 - fx) * fy, N) + np.bincount(k + _NG + 1, a * fx * fy, N)).reshape(2, _NB, _NG, _NG)
    ffy = np.fft.fftfreq(_NG)[:, None]; ffx = np.fft.rfftfreq(_NG)[None, :]; F = _sf.rfft2(I) * np.exp(-2 * (np.pi * 2.0 / _PX) ** 2 * (ffx ** 2 + ffy ** 2))
    I0, J0 = np.triu_indices(_NB, 1); R = _sf.irfft2((F[:, J0] * np.conj(F[:, I0])).sum(0), (_NG, _NG)).reshape(I0.size, -1); dts = (tb[J0] - tb[I0]) / _PX
    def Cw(U, V):
        C = np.zeros(U.shape)
        for q in range(I0.size):
            Xs = U * dts[q]; Ys = V * dts[q]; X0 = np.floor(Xs); Y0 = np.floor(Ys); gx_ = Xs - X0; gy_ = Ys - Y0; X0 = X0.astype(int) % _NG; Y0 = Y0.astype(int) % _NG; X1 = (X0 + 1) % _NG; Y1 = (Y0 + 1) % _NG; r = R[q]
            C += r[Y0 * _NG + X0] * (1 - gx_) * (1 - gy_) + r[Y0 * _NG + X1] * gx_ * (1 - gy_) + r[Y1 * _NG + X0] * (1 - gx_) * gy_ + r[Y1 * _NG + X1] * gx_ * gy_
        return C
    g = np.arange(-700.0, 700.1, 30.0); U, V = np.meshgrid(g, g, indexing="ij"); C = Cw(U, V); i, j = np.unravel_index(C.argmax(), C.shape); w = np.array([g[i], g[j]]); h = 15.0
    for _ in range(4):
        f = Cw(w[0] + h * _ST[:, 0], w[1] + h * _ST[:, 1]); c0 = f[0]; gx = (f[1] - f[2]) / (2 * h); gy = (f[3] - f[4]) / (2 * h); hxx = (f[1] + f[2] - 2 * c0) / h ** 2; hyy = (f[3] + f[4] - 2 * c0) / h ** 2
        hxy = (f[5] - c0 - gx * h - gy * h - 0.5 * hxx * h * h - 0.5 * hyy * h * h) / (h * h); lam, Q = np.linalg.eigh(np.array([[hxx, hxy], [hxy, hyy]]))
        lam = np.minimum(lam, 0) - _DAMP * np.abs(lam).max() - 1e-30; s = -(Q @ ((Q.T @ np.array([gx, gy])) / lam)); nr = np.hypot(*s)
        if nr > 2 * h: s *= 2 * h / nr
        w = w + s
        if nr < 0.5: break
    return w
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
    u = np.clip((np.abs(X) - _A * k) / ((_B - _A) * k), 0.0, 1.0); return 1.0 - u * u * (3.0 - 2.0 * u)
def _win(X, Y, k=1.0): return _tap(X, k) * _tap(Y, k)
def _contrasts(x, y, t, a, pol, W, sig, half):
    n, h, K2, r, c = _lv(sig, half); S = W.shape[0]; N = 2 * n * n
    X = ((x[None] - W[:, :1] * t[None]) / h + n / 2).ravel(); Y = ((y[None] - W[:, 1:] * t[None]) / h + n / 2).ravel()
    i = np.floor(X); j = np.floor(Y); fx = X - i; fy = Y - j; ok = (i >= 0) & (j >= 0) & (i < n - 1) & (j < n - 1)
    off = (np.arange(S)[:, None] * N + pol[None] * n * n).ravel(); ww = np.tile(a, S)
    i = i[ok].astype(int); j = j[ok].astype(int); fx = fx[ok]; fy = fy[ok]; ww = ww[ok]; k = off[ok] + j * n + i
    gx = 1 - fx; a0 = ww * (1 - fy); a1 = ww * fy
    I = np.bincount(np.concatenate((k, k + 1, k + n, k + n + 1)), np.concatenate((a0 * gx, a0 * fx, a1 * gx, a1 * fx)), S * N)
    F = _sf.rfft2(I.reshape(S * 2, n, n).astype(np.float32)); F = F[:, r, :][:, :, c]; P = F.real.astype(float) ** 2 + F.imag.astype(float) ** 2; P *= K2; return P.reshape(S, -1).sum(1)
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
            if nr < 0.1 * h: break
    return w
_LEVELS = ((3.0, 40.0, 1, 1.5), (1.5, 20.0, 2, 1.5), (1.0, 15.0, 2, 1.5), (0.75, 10.0, 2, 1.5))
def _hess(x, y, t, pol, w, sig, h, ks):
    a = _win(x - w[0] * t, y - w[1] * t, ks); k = a > 0; f = _contrasts(x[k], y[k], t[k], a[k], pol[k], w[None] + h * _ST, sig, _B * ks + 1.0)
    c0 = f[0]; gx = (f[1] - f[2]) / (2 * h); gy = (f[3] - f[4]) / (2 * h); hxx = (f[1] + f[2] - 2 * c0) / h ** 2; hyy = (f[3] + f[4] - 2 * c0) / h ** 2
    hxy = (f[5] - c0 - gx * h - gy * h - 0.5 * hxx * h * h - 0.5 * hyy * h * h) / (h * h); return np.array([[hxx, hxy], [hxy, hyy]])
def _cov(x, y, t, pol, w, sig, ks):
    # sandwich covariance H^-1 (sum_i g_i g_i^T) H^-1 of the contrast maximiser, events treated as independent
    a = _win(x - w[0] * t, y - w[1] * t, ks); k = a > 0; x, y, t, pol, a = x[k], y[k], t[k], pol[k], a[k]
    n, h, _, _, _ = _lv(sig, _B * ks + 1.0); X = (x - w[0] * t) / h + n / 2; Y = (y - w[1] * t) / h + n / 2
    i = np.clip(np.floor(X).astype(int), 0, n - 2); j = np.clip(np.floor(Y).astype(int), 0, n - 2); fx = X - i; fy = Y - j; kk = pol * n * n + j * n + i
    I = (np.bincount(kk, a * (1 - fx) * (1 - fy), 2 * n * n) + np.bincount(kk + 1, a * fx * (1 - fy), 2 * n * n) + np.bincount(kk + n, a * (1 - fx) * fy, 2 * n * n) + np.bincount(kk + n + 1, a * fx * fy, 2 * n * n)).reshape(2, n, n)
    fyy = np.fft.fftfreq(n)[:, None]; fxx = np.fft.rfftfreq(n)[None, :]; K = np.exp(-4 * (np.pi * sig / h) ** 2 * (fxx ** 2 + fyy ** 2))
    Fi = _sf.rfft2(I) * K; Jx = _sf.irfft2(Fi * (2j * np.pi * fxx), (n, n)) / h; Jy = _sf.irfft2(Fi * (2j * np.pi * fyy), (n, n)) / h
    def samp(Z): Z = Z.reshape(-1); return Z[kk] * (1 - fx) * (1 - fy) + Z[kk + 1] * fx * (1 - fy) + Z[kk + n] * (1 - fx) * fy + Z[kk + n + 1] * fx * fy
    g = -2 * (a * t)[:, None] * np.stack((samp(Jx), samp(Jy)), 1); G = g.T @ g
    H = _hess(x, y, t, pol, w, sig, 10.0, ks); Hi = np.linalg.inv(H - 1e-9 * np.abs(H).max() * np.eye(2)); return Hi @ G @ Hi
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
    pol = (p > 0).astype(int); sub = slice(None)
    a0 = np.where((np.abs(x) < 40) & (np.abs(y) < 40), np.cos(np.pi * x / 80) ** 2 * np.cos(np.pi * y / 80) ** 2, 0.0); w = _coarse(x[sub], y[sub], t[sub], p[sub], a0[sub])
    ks = _scale(x, y, t, w); w = _refine(x, y, t, pol, w, _LEVELS, ks)
    if ks > 1.05:
        wc = _refine(x, y, t, pol, w, (_LEVELS[1], _LEVELS[3]), 1.0); D = wc - w
        try: d = np.sqrt(max(D @ np.linalg.solve(_KAP ** 2 * _cov(x, y, t, pol, wc, 0.75, 1.0), D), 0.0))
        except np.linalg.LinAlgError: d = 0.0
        u = np.clip((d - _D1) / _D1, 0, 1); w = w + u * u * (3 - 2 * u) * D
    return float(w[0]), float(w[1])
