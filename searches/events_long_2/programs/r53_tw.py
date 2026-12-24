import numpy as np
import scipy.fft as _fft
from scipy.ndimage import maximum_filter
# r53 = r51 with a time weight 1 - 0.4 (t / 0.1)^2 on every event (the answer is for t = 0; motion can change within the 200 ms).
# r51 = r48 with power-of-two thinning of very large patches too (the kept set no longer depends on how many events the crop leaves).
# r48 = r46 with fusion allowance 45 px/s and 10k events in the last wide step.
# r46 = r44 with up to 16k events in the final centre steps and guards (fewer than 100 events -> 0, speed capped at 1500 px/s).
# r44 = r43 with wide window 16/32 px and up to 150k events kept.
# r43 = r40 with a smaller wide window (flat 20, zero at 40 px): less leak from far surroundings.
# r40 = r39 with the wide window also refined at 1.0 px smoothing (its answer moves more exactly with the scene).
# r39 = r38 with sharper final smoothing (0.8 then 0.6 px on 0.4 px cells).
# r38 = r35 with lighter damping (2% of the largest curvature) - the centre follows its own data more, the anchor still holds flat directions.
# r35 = r34 with weaker fusion (allowance 30 px/s): the centre answer is trusted more.
# r34 = r33 with centre starts only from the wide answer and the co-moving centre map (both move with the scene), not from the static map.
# r33 = r32 with analytic Newton derivatives (images of a, a t, a t^2; window weights frozen per step) instead of 6-point finite differences (speed).
# r32 = r29 + exact Fourier fixed-point start for the wide window.
# r29 = r28 with coarser cells (bilinear allows them), fewer steps, float32 transforms (speed).
# r28 = r27 with a smooth contrast (bilinear splat, double precision) and power-of-two thinning, so Newton paths do not depend on tiny start differences.
# r27 = r26 + centre starts closer than 30 px/s to the wide answer are dropped (same valley) and the centre refinement is anchored at its start.
# r26 = r25 + the covariance curvature is re-measured at the final point (6 px/s stencil), so the fusion weights move with the scene.
# r25 = r24 + the wide start is the exact (Fourier-evaluated, Newton) peak of the co-moving correlation, iterated to a fixed point: it moves with the scene.
# r24 = r22 (r09 choices) with r09's finer cells restored and Newton run to convergence (up to 4 final steps, stop below 0.08 px/s).
# r22 = consolidated r09..r17 with switches; defaults reproduce r09's choices (no anchor, plain covariance, best centre contrast wins) with r15/r16 speed-ups.
# r17 = r16 with the co-moving wide correlation map iterated twice (a fixed point that moves with the scene).
# r16 = r15 with cached correlation sampling, no separate screening evaluation, one step less at the end (speed).
# r15 = r14 with coarser cells where the smoothing allows (speed).
# r14 = r13 + bilinear binning of the slices and a second, co-moving wide correlation map for the wide start (start moves with the scene).
# r13 = r12 + damping anchored at the start (flat directions stay put) + another centre basin is accepted only if it is well determined (all std < 8 px/s).
# r12 = r11 + covariance from the curvature over a wide velocity baseline (12 px/s), so aperture directions get a large variance.
# r11 = r09 + the centre keeps the basin reached from the wide answer unless another start gives a clearly (5%) higher centre contrast.
# r09 = r08 with the centre correlation map computed in the frame moving with the wide answer (Fourier-shifted slices), so its peaks move exactly with the scene.
# r08 = r07 with fusion per eigen-direction of the centre covariance (bounded), 4 peaks per correlation map.
# r07: velocity at the centre from the centre of the patch only, over the full 200 ms.
# Objective: normalised contrast (sum of squared Gaussian-smoothed per-polarity image of events warped to t=0, minus the events' self term, divided by the
# squared window weight) inside a travelling window (flat to 8 px, smooth taper to 0 at 16 px around the centre on the warped positions).
# Starts: peaks of pairwise slice cross-correlation maps (wide- and centre-weighted) and the answer of a wide window (24/48 px). Every start is refined in the
# centre window; the one with the highest centre contrast wins. Then fusion with the wide answer, direction by direction, by the sandwich covariance of
# the centre answer (w = w_c + C_c (C_c + C_w + B)^-1 (w_w - w_c)): the wide window only fills in what the centre cannot see (aperture).
# Thinning by a hash of the timestamp, so a moved copy of the recording keeps the same events.
WIDE = (16.0, 32.0)
NARROW = (8.0, 16.0)
BIAS = 45.0
KAPPA = 2.0
NTOT = 150000
NTOP = 3
TWD = 0.4
CONV = 0.02
USE_HCOV = True
ANCHOR = True
DEDUP = 30.0
SELECT = 'max'
NFIX = 2
MARG = 0.05
HCOV = 6.0
DAMP = 0.02
ALTSD = 8.0
LAST = {}


def _tap(X, A, Bz):
    u = np.clip((np.abs(X) - A) / (Bz - A), 0.0, 1.0); return 1.0 - u * u * (3.0 - 2.0 * u)


def _tw(t): return 1.0 - TWD * (t / 0.1) ** 2          # events near t = 0 count more (the motion may change during the 200 ms)


def _hash(t): return ((np.round(t * 1e6).astype(np.int64) * 2654435761) % 4294967296) / 4294967296.0


# ---------------- starts: pairwise slice cross-correlation maps
_NB = 16; _NG = 64; _PX = 2.0
_g = np.arange(-800.0, 800.1, 20.0); _U, _V = np.meshgrid(_g, _g, indexing="ij")
_cx = (np.arange(_NG) - _NG // 2) * _PX


def _peaks(C, g, top, base):
    pk = (C == maximum_filter(C, 3)) & (C > 0); ii, jj = np.nonzero(pk); o = np.argsort(-C[ii, jj])[:top]; res = []
    for i, j in zip(ii[o], jj[o]):
        i = min(max(i, 1), g.size - 2); j = min(max(j, 1), g.size - 2); Z = C[i - 1:i + 2, j - 1:j + 2]
        gx = (Z[2, 1] - Z[0, 1]) / 2; gy = (Z[1, 2] - Z[1, 0]) / 2; hxx = Z[2, 1] + Z[0, 1] - 2 * Z[1, 1]; hyy = Z[1, 2] + Z[1, 0] - 2 * Z[1, 1]
        hxy = (Z[2, 2] + Z[0, 0] - Z[2, 0] - Z[0, 2]) / 4; H = np.array([[hxx, hxy], [hxy, hyy]]); lam, Q = np.linalg.eigh(H); lam = np.minimum(lam, -0.05 * np.abs(lam).max() - 1e-30)
        d = -(Q @ ((Q.T @ np.array([gx, gy])) / lam)); res.append(base + np.array([g[i], g[j]]) + (g[1] - g[0]) * np.clip(d, -1, 1))
    return res if res else [base.copy()]


_CM = {}


_MASK = (np.fft.rfftfreq(_NG)[None, :] ** 2 + np.fft.fftfreq(_NG)[:, None] ** 2) < 0.35 ** 2


def _lagspec(F, cnt):
    # cross spectra of slice pairs L apart, summed over pairs and polarities, only at the frequencies the smoothing leaves
    Fm = F[:, :, _MASK]; out = []
    for L in range(1, 5):
        ok = (cnt[:-L] > 0) & (cnt[L:] > 0)
        if ok.any(): out.append((L, (Fm[:, L:][:, ok] * np.conj(Fm[:, :-L][:, ok])).sum((0, 1))))
    return out


def _corrmap(F, cnt, tb, g):
    # sum over slice lags L of the cross-correlation sampled at the displacement v * L * slice length (bilinear, sampling tables cached)
    key = id(g)
    if key not in _CM:
        U, V = np.meshgrid(g, g, indexing="ij"); tab = []
        for L in range(1, 5):
            d = L * 0.2 / _NB; X = U * d / _PX; Y = V * d / _PX; X0 = np.floor(X); Y0 = np.floor(Y); fx_ = (X - X0).ravel(); fy_ = (Y - Y0).ravel()
            X0 = X0.astype(int).ravel() % _NG; Y0 = Y0.astype(int).ravel() % _NG; X1 = (X0 + 1) % _NG; Y1 = (Y0 + 1) % _NG
            tab.append((np.stack([Y0 * _NG + X0, Y0 * _NG + X1, Y1 * _NG + X0, Y1 * _NG + X1]), np.stack([(1 - fx_) * (1 - fy_), fx_ * (1 - fy_), (1 - fx_) * fy_, fx_ * fy_])))
        _CM[key] = tab
    C = np.zeros(g.size * g.size); full = np.zeros((_NG, _NG // 2 + 1), complex)
    for L, Sm in F:
        full[_MASK] = Sm; R = _fft.irfft2(full, (_NG, _NG)).ravel(); ix, wt = _CM[key][L - 1]
        C += (R[ix] * wt).sum(0)
    return C.reshape(g.size, g.size)


_gr = np.arange(-400.0, 400.1, 20.0)


class _Slices:
    def __init__(self, x, y, t, p):
        b = np.clip(((t + 0.1) / 0.2 * _NB).astype(int), 0, _NB - 1); self.cnt = np.bincount(b, minlength=_NB); self.tb = np.bincount(b, t, _NB) / np.maximum(self.cnt, 1)
        X = np.clip(x / _PX + _NG // 2, 0, _NG - 1.001); Y = np.clip(y / _PX + _NG // 2, 0, _NG - 1.001); ix = np.floor(X).astype(int); iy = np.floor(Y).astype(int); fx = X - ix; fy = Y - iy
        q = (p > 0).astype(int); k = ((q * _NB + b) * _NG + iy) * _NG + ix; M = 2 * _NB * _NG * _NG      # bilinear binning: the maps move smoothly with the events
        self.I = (np.bincount(k, (1 - fx) * (1 - fy), M) + np.bincount(k + 1, fx * (1 - fy), M) + np.bincount(k + _NG, (1 - fx) * fy, M) + np.bincount(k + _NG + 1, fx * fy, M)).reshape(2, _NB, _NG, _NG)
        fy = np.fft.fftfreq(_NG)[:, None]; fx = np.fft.rfftfreq(_NG)[None, :]; self.fx, self.fy = fx, fy; self.G = np.exp(-2 * (np.pi * 2.0 / _PX) ** 2 * (fx ** 2 + fy ** 2))

    def static(self, rad, top):
        a = np.where(np.abs(_cx) < rad, np.cos(np.pi * _cx / (2 * rad)) ** 2, 0.0); F = _fft.rfft2(self.I * (a[:, None] * a[None, :])) * self.G
        return _peaks(_corrmap(_lagspec(F, self.cnt), self.cnt, self.tb, _g), _g, top, np.zeros(2))

    def shifted(self, w, rad):
        # spectra of the slices shifted into the frame moving with w (Fourier phase ramp, sub-cell exact) and weighted around the centre (cached)
        key = (float(w[0]), float(w[1]), rad)
        if not hasattr(self, 'cache'): self.cache = {}
        if key not in self.cache:
            ph = np.exp(2j * np.pi * (self.fx * (w[0] * self.tb[:, None, None]) + self.fy * (w[1] * self.tb[:, None, None])) / _PX)
            if not hasattr(self, 'FI'): self.FI = _fft.rfft2(self.I)
            Is = _fft.irfft2(self.FI * ph[None], (_NG, _NG))
            a = np.where(np.abs(_cx) < rad, np.cos(np.pi * _cx / (2 * rad)) ** 2, 0.0); self.cache[key] = _lagspec(_fft.rfft2(Is * (a[:, None] * a[None, :])) * self.G, self.cnt)
        return self.cache[key]

    def moving(self, w, rad, top):
        # slices shifted (Fourier phase ramp, sub-cell exact) into the frame moving with w, then weighted around the centre: peaks of the relative motion
        F = self.shifted(w, rad)
        return _peaks(_corrmap(F, self.cnt, self.tb, _gr), _gr, top, np.asarray(w, float))


    def refine_peak(self, w, rad, e0=None, iters=4):
        # exact (Fourier-evaluated, no grid) Newton maximisation of the co-moving correlation sum_L R_L(e * L * dt / cell) over the relative velocity e
        F = self.shifted(w, rad)
        m = _MASK; fx = np.broadcast_to(self.fx, m.shape)[m]; fy = np.broadcast_to(self.fy, m.shape)[m]
        RW = np.where((fx == 0) | (fx == 0.5), 1.0, 2.0)
        terms = [(L * 0.2 / _NB / _PX, S * RW) for L, S in F]
        if not terms: return np.asarray(w, float)
        e = np.zeros(2) if e0 is None else np.asarray(e0, float) - w
        for _ in range(iters):
            g = np.zeros(2); H = np.zeros((2, 2))
            for d, S in terms:
                z = S * np.exp(2j * np.pi * d * (fx * e[0] + fy * e[1])); kx = 2 * np.pi * d * fx; ky = 2 * np.pi * d * fy
                iz = (1j * z).real; rz = z.real
                g += np.array([np.sum(kx * iz), np.sum(ky * iz)]); H -= np.array([[np.sum(kx * kx * rz), np.sum(kx * ky * rz)], [np.sum(kx * ky * rz), np.sum(ky * ky * rz)]])
            lam, Q = np.linalg.eigh(H); lam = np.minimum(lam, 0) - 0.02 * np.abs(lam).max() - 1e-30; st = -(Q @ ((Q.T @ g) / lam)); nr = np.hypot(*st)
            if nr > 15: st *= 15 / nr
            e = e + st
            if nr < 0.05: break
        return np.asarray(w, float) + e


# ---------------- normalised window contrast at several velocities at once (nearest-cell splat on a fine grid)
_KC = {}


def _kern(sig, n, h):
    key = (sig, n, h)
    if key not in _KC:
        fy = np.fft.fftfreq(n)[:, None]; fx = np.fft.rfftfreq(n)[None, :]; K = np.exp(-4 * (np.pi * sig / h) ** 2 * (fx ** 2 + fy ** 2)); K[:, 1:-1] *= 2
        _KC[key] = (K, float(K.sum()) / (n * n))
    return _KC[key]


def _nsize(Bz, sig, h): return int(np.ceil((2 * Bz + 6 * sig + 4) / h / 16)) * 16


def _contrasts(x, y, t, pol, W, A, Bz, sig, h):
    S = W.shape[0]; n = _nsize(Bz, sig, h); K, k0 = _kern(sig, n, h)
    Xw = x[None] - W[:, :1] * t[None]; Yw = y[None] - W[:, 1:] * t[None]; a = (_tap(Xw, A, Bz) * _tap(Yw, A, Bz) * _tw(t)[None]).ravel()
    X = Xw.ravel() * (1.0 / h) + n / 2; Y = Yw.ravel() * (1.0 / h) + n / 2; i = np.floor(X); j = np.floor(Y); fx = X - i; fy = Y - j; sidx = np.repeat(np.arange(S), x.size)
    ok = (a > 0) & (i >= 0) & (j >= 0) & (i < n - 1) & (j < n - 1)      # bilinear splat: the contrast is a smooth function of the velocity
    kk = (((sidx * 2 + np.tile(pol, S)) * n + j.astype(np.int64)) * n + i.astype(np.int64))[ok]; a_ = a[ok]; fx = fx[ok]; fy = fy[ok]; M = S * 2 * n * n
    a1 = a_ * fy; a0 = a_ - a1; b1 = a0 * fx; b3 = a1 * fx
    I = (np.bincount(kk, a0 - b1, M) + np.bincount(kk + 1, b1, M) + np.bincount(kk + n, a1 - b3, M) + np.bincount(kk + n + 1, b3, M)).reshape(S * 2, n, n)
    F = _fft.rfft2(I.astype(np.float32)); P = (F.real.astype(float) ** 2 + F.imag.astype(float) ** 2) * K
    c = P.reshape(S, -1).sum(1).astype(float) / (n * n); sw = np.bincount(sidx, a, S); s2 = np.bincount(sidx, a * a, S)
    return (c - s2 * k0) / np.maximum(sw, 1e-9) ** 2


_ST = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1)], float)


def _sel(x, y, t, hs, w, Bz, marg, nmax):
    X = x - w[0] * t; Y = y - w[1] * t; m = (np.abs(X) < Bz + marg) & (np.abs(Y) < Bz + marg); c = m.sum()
    if c > nmax: m &= hs < 0.5 ** np.ceil(np.log2(c / nmax))      # power-of-two keep fraction: the kept set does not flicker with tiny moves
    return np.nonzero(m)[0]


_GC = {}


def _gridf(n):
    if n not in _GC:
        fx = np.fft.rfftfreq(n)[None, :]; fy = np.fft.fftfreq(n)[:, None]; RW = np.full((1, fx.size), 2.0); RW[0, 0] = 1.0; RW[0, -1] = 1.0
        _GC[n] = (np.broadcast_to(fx, (n, fx.size)), np.broadcast_to(fy, (n, fx.size)), RW)
    return _GC[n]


def _an_step(x, y, t, pol, w, A, Bz, sig, h):
    # analytic gradient and Hessian of the windowed contrast (window weights frozen at w), images of a, a t, a t^2 per polarity (bilinear splat)
    n = _nsize(Bz, sig, h); fx, fy, RW = _gridf(n)
    X = x - w[0] * t; Y = y - w[1] * t; a = _tap(X, A, Bz) * _tap(Y, A, Bz) * _tw(t)
    Xc = X / h + n / 2; Yc = Y / h + n / 2; i = np.floor(Xc); j = np.floor(Yc); ex = Xc - i; ey = Yc - j
    ok = (a > 0) & (i >= 0) & (j >= 0) & (i < n - 1) & (j < n - 1)
    kk = ((pol * n + j.astype(np.int64)) * n + i.astype(np.int64))[ok]; a = a[ok]; ex = ex[ok]; ey = ey[ok]; tt = t[ok]; M = 2 * n * n
    c00 = (1 - ex) * (1 - ey); c10 = ex * (1 - ey); c01 = (1 - ex) * ey; c11 = ex * ey; idx = np.concatenate((kk, kk + 1, kk + n, kk + n + 1)); cw = np.concatenate((c00, c10, c01, c11))
    I = np.stack([np.bincount(idx, cw * np.tile(q, 4), M) for q in (a, a * tt, a * tt * tt)]).reshape(3, 2, n, n)
    Fa, Fb, Fc = _fft.rfft2(I.astype(np.float32)); G2 = np.exp(-4 * (np.pi * sig / h) ** 2 * (fx ** 2 + fy ** 2)) * RW
    W = a.sum(); s2 = (a * a).sum(); k0 = float(G2.sum()) / (n * n)
    PA = (Fa.real.astype(float) ** 2 + Fa.imag.astype(float) ** 2) * G2; c = PA.sum() / (n * n)
    X1 = (np.conj(Fa) * Fb).astype(complex); im = (X1.imag * G2).sum(0); q2 = ((Fb.real.astype(float) ** 2 + Fb.imag.astype(float) ** 2) - (np.conj(Fa) * Fc).real.astype(float)).sum(0) * G2
    k2 = 2 * np.pi / h; g = -2 * k2 * np.array([np.sum(im * fx), np.sum(im * fy)]) / (n * n)
    H = 2 * k2 * k2 * np.array([[np.sum(q2 * fx * fx), np.sum(q2 * fx * fy)], [np.sum(q2 * fx * fy), np.sum(q2 * fy * fy)]]) / (n * n)
    W2 = max(W, 1e-9) ** 2; return (c - s2 * k0) / W2, g / W2, H / W2


def _refine(x, y, t, pol, hs, w, A, Bz, levels, anchor=None, free=False):
    # Newton steps (analytic derivatives) with Levenberg damping that pulls towards the anchor (the start) in directions without curvature
    H = None; c0 = -np.inf; a_ = np.array(w, float) if anchor is None else np.asarray(anchor, float)
    for sig, hp, hv, it, nm in levels:
        for _ in range(it):
            k = _sel(x, y, t, hs, w, Bz, 1.0, nm)
            if k.size < 20: return w, None, -np.inf
            c0, g, H = _an_step(x[k], y[k], t[k], pol[k], w, A, Bz, sig, hp); h = hv
            lam, Q = np.linalg.eigh(H)
            mu = DAMP * np.abs(lam).max() + 1e-30; lam = np.minimum(lam, 0) - mu; s = -(Q @ ((Q.T @ (g - (mu if (ANCHOR and not free) else 0.0) * (w - a_))) / lam)); nr = np.hypot(*s)
            if nr > 2 * h: s *= 2 * h / nr
            w = w + s
            if nr < CONV * h: break
    return w, H, c0


def _cov(x, y, t, pol, hs, w, A, Bz, sig, h, H, nm):
    # sandwich covariance H^-1 (sum_i g_i g_i^T) H^-1 of the normalised contrast maximiser (events treated as independent, inflated by KAPPA^2)
    if H is None: return np.eye(2) * 1e8
    k = _sel(x, y, t, hs, w, Bz, 0.1 * 2 * HCOV + 1, nm); x, y, t, pol = x[k], y[k], t[k], pol[k]; n = _nsize(Bz, sig, h)
    H0 = H
    # curvature over a wide velocity baseline (HCOV px/s): a nearly flat direction (aperture) must not look sharp because of small wiggles
    f = _contrasts(x, y, t, pol, w[None] + HCOV * _ST, A, Bz, sig, h); c0 = f[0]; q = HCOV
    gx = (f[1] - f[2]) / (2 * q); gy = (f[3] - f[4]) / (2 * q); hxx = (f[1] + f[2] - 2 * c0) / q ** 2; hyy = (f[3] + f[4] - 2 * c0) / q ** 2
    hxy = (f[5] - c0 - gx * q - gy * q - 0.5 * hxx * q * q - 0.5 * hyy * q * q) / (q * q); H = np.array([[hxx, hxy], [hxy, hyy]]) if USE_HCOV else H0
    X = x - w[0] * t; Y = y - w[1] * t; a = _tap(X, A, Bz) * _tap(Y, A, Bz) * _tw(t); W = a.sum()
    if W <= 0: return np.eye(2) * 1e8
    i = np.clip(np.floor(X / h + n / 2 + 0.5), 0, n - 1).astype(int); j = np.clip(np.floor(Y / h + n / 2 + 0.5), 0, n - 1).astype(int)
    I = np.bincount((pol * n + j) * n + i, a, 2 * n * n).reshape(2, n, n)
    fyy = np.fft.fftfreq(n)[:, None]; fxx = np.fft.rfftfreq(n)[None, :]; K = np.exp(-4 * (np.pi * sig / h) ** 2 * (fxx ** 2 + fyy ** 2))
    Fi = _fft.rfft2(I) * K; Jx = _fft.irfft2(Fi * (2j * np.pi * fxx), (n, n)) / h; Jy = _fft.irfft2(Fi * (2j * np.pi * fyy), (n, n)) / h
    g = (2 * a * t / W ** 2)[:, None] * np.stack((Jx[pol, j, i], Jy[pol, j, i]), 1); G = g.T @ g * (KAPPA ** 2)
    lam, Q = np.linalg.eigh(H); lam = np.minimum(lam, 0) - 1e-3 * np.abs(lam).max() - 1e-30; Hi = Q @ np.diag(1 / lam) @ Q.T
    return Hi @ G @ Hi + 1e-6 * np.eye(2)


LW = ((3.0, 1.5, 20.0, 2, 4000), (1.5, 1.0, 10.0, 2, 4000), (1.0, 0.75, 6.0, 2, 10000))
LTRY = ((2.0, 1.0, 12.0, 1, 3000), (1.5, 0.75, 8.0, 1, 3000))
LFIN = ((0.8, 0.4, 6.0, 2, 16000), (0.6, 0.4, 4.0, 3, 16000))


def estimate(x, y, t, p):
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float); p = np.asarray(p, float)
    if t.size < 100: return 0.0, 0.0                    # too few events to say anything
    hs = _hash(t)
    if t.size > NTOT: fr = 0.5 ** np.ceil(np.log2(t.size / NTOT)); k = hs < fr; x, y, t, p, hs = x[k], y[k], t[k], p[k], hs[k] / fr   # power-of-two keep fraction: a pushed copy keeps the same events
    pol = (p > 0).astype(np.int64)
    SL = _Slices(x, y, t, p); cw = SL.static(40.0, 2); w1 = cw[0]
    for _ in range(NFIX): w1 = SL.refine_peak(w1, 40.0, SL.moving(w1, 40.0, 1)[0] if _ == 0 else None)
    A, Bz = WIDE; ww, Hw, _ = _refine(x, y, t, pol, hs, w1, A, Bz, LW, free=True); Cw = _cov(x, y, t, pol, hs, ww, A, Bz, LW[-1][0], LW[-1][1], Hw, LW[-1][4])
    cc = [SL.refine_peak(ww, 20.0, c) for c in SL.moving(ww, 20.0, NTOP)]
    A, Bz = NARROW; cand = []
    for c in [ww] + cc:
        if all(np.hypot(*(c - d)) > DEDUP for d in cand): cand.append(np.array(c, float))
    sc = []
    for c in cand:
        wc, H, _ = _refine(x, y, t, pol, hs, c, A, Bz, LTRY)
        sc.append((_ if H is not None else -np.inf, (wc, c)))
    if SELECT == 'max':
        # the two best screened starts are refined to the end; the higher centre contrast wins
        sc.sort(key=lambda a: -a[0]); best = None
        for f, (wc, c) in sc[:2]:
            w2, H2, c1 = _refine(x, y, t, pol, hs, wc, A, Bz, LFIN, c)
            if H2 is not None and (best is None or c1 > best[0]): best = (c1, w2, H2)
        if best is None: return float(ww[0]), float(ww[1])
        _, wn, H = best; Cn = _cov(x, y, t, pol, hs, wn, A, Bz, LFIN[-1][0], LFIN[-1][1], H, LFIN[-1][4])
    else:
        # the start that came from the wide answer keeps the centre unless another start is clearly (MARG) better there
        o = int(np.argmax([a[0] for a in sc[1:]])) + 1 if len(sc) > 1 else 0
        wn, H, c0 = _refine(x, y, t, pol, hs, sc[0][1][0], A, Bz, LFIN, sc[0][1][1]); Cn = _cov(x, y, t, pol, hs, wn, A, Bz, LFIN[-1][0], LFIN[-1][1], H, LFIN[-1][4])
        if o > 0:
            w2, H2, c1 = _refine(x, y, t, pol, hs, sc[o][1][0], A, Bz, LFIN, sc[o][1][1])
            if c1 > c0 * (1 + MARG) and np.hypot(*(w2 - wn)) > 3:
                C2 = _cov(x, y, t, pol, hs, w2, A, Bz, LFIN[-1][0], LFIN[-1][1], H2, LFIN[-1][4])
                if np.sqrt(np.linalg.eigvalsh(C2).max()) < ALTSD: wn, Cn = w2, C2      # another basin only on clear and well-determined evidence

    LAST['res'] = [(ww, Cw), (wn, Cn)]; LAST['cand'] = cand
    lam, Q = np.linalg.eigh(Cn); cw_ = np.einsum('ik,ij,jk->k', Q, Cw, Q); s = lam / (lam + cw_ + BIAS ** 2); w = wn + Q @ (s * (Q.T @ (ww - wn)))
    sp = np.hypot(*w)
    if not np.isfinite(sp): return 0.0, 0.0
    if sp > 1500: w = w * (1500 / sp)                   # beyond any plausible image speed
    return float(w[0]), float(w[1])
