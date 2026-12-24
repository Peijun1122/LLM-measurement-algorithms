"""r05: r04 + both spectra low-passed (Gaussian 0.8 px, kills noise-noise beating at high frequency), atmosphere
pixels only mildly down-weighted in the fine fit (KT=.1) but strongly in the coarse search, 3 robust passes (3 MAD).
r04: as r03 but the coarse start is a masked normalised cross-correlation (overlap and atmosphere masks handled for every lag). r03: telluric-divided, envelope-normalised sinc-shift template fit B = P(x) A(x - v) (as r02), but the start is chosen by the
fit's own chi^2 on a fine grid around the three best correlation peaks, Gauss-Newton runs to convergence without re-weighting,
then one robust pass (residuals against the noise model, scale from the converged fit) and a final convergence."""
import numpy as np
from scipy.ndimage import percentile_filter, gaussian_filter1d, minimum_filter1d

STEP = 800.
KT = .1
NROB, CR = 3, 3

MODE, SIG, DIL = "g", 0.8, 5


def lowpass(a, b):
    n = len(a); f = np.fft.rfftfreq(2 * n)
    Fa, Fb = np.fft.rfft(np.r_[a, a[::-1]]), np.fft.rfft(np.r_[b, b[::-1]])
    if MODE == "g":
        Ha = Hb = np.exp(-2 * np.pi ** 2 * SIG ** 2 * f ** 2)
    else:
        def wien(Fx):
            P = gaussian_filter1d(np.abs(Fx) ** 2, 4); N = np.median(P[f > .35]); return np.clip((P - N) / np.maximum(P, 1e-30), 0, 1)
        Ha, Hb = wien(Fa), wien(Fb)
        if MODE == "ws": Ha = Hb = np.sqrt(Ha * Hb)
        else: Ha = Hb = .5 * (Ha + Hb)
    return np.fft.irfft(Fa * Ha, 2 * n)[:n], np.fft.irfft(Fb * Hb, 2 * n)[:n]


def cont(S, w=201):
    return np.maximum(gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"), w / 3, mode="nearest"), 1e-9)


def noise2(S):
    d = S[2:] - 2 * S[1:-1] + S[:-2]
    s = 1.4826 * np.median(np.abs(d)) / np.sqrt(6)
    return max(s * s, 1e-10)


def ccf_peaks(a, b, wa, wb, R=90, k=3):
    """masked normalised cross-correlation of the depth signals (correct overlap and masks for every lag)"""
    n = len(a); N2 = 2 * n
    p, q = 1 - a, 1 - b
    fx = lambda u: np.fft.rfft(u, N2)
    cr = lambda u, v: np.fft.irfft(np.conj(fx(u)) * fx(v), N2)
    num = cr(wa * p, wb * q); da = cr(wa * p * p, wb); db = cr(wa, wb * q * q)
    L = np.arange(-R, R + 1)
    y = num[L] / np.sqrt(np.maximum(da[L] * db[L], 1e-30))
    pk = np.flatnonzero((y[1:-1] >= y[:-2]) & (y[1:-1] >= y[2:])) + 1
    pk = pk[np.argsort(y[pk])[::-1][:k]]
    return [float(L[i]) for i in pk] if len(pk) else [float(L[y.argmax()])]


class Shifter:
    def __init__(self, a):
        n = len(a); self.n = n
        self.a0, self.a1 = a[:8].mean(), a[-8:].mean()
        x = np.arange(n); self.sl = (self.a1 - self.a0) / (n - 1)
        d = a - (self.a0 + self.sl * x)
        self.F = np.fft.rfft(np.r_[d, d[::-1]]); self.f = np.fft.rfftfreq(2 * n)

    def __call__(self, v, deriv=True):
        n = self.n; x = np.arange(n)
        ph = np.exp(-2j * np.pi * self.f * v) * self.F
        s = np.fft.irfft(ph, 2 * n)[:n] + self.a0 + self.sl * (x - v)
        if not deriv: return s, None
        ds = np.fft.irfft(ph * (2j * np.pi * self.f), 2 * n)[:n] + self.sl
        return s, ds


def taper(u, n, w=8.):
    return np.clip(np.minimum(u, n - 1 - u) / w, 0, 1)


class Fit:
    def __init__(self, A, B, T):
        n = len(A); self.n = n; self.x = x = np.arange(n, dtype=float)
        Tc = np.clip(T, .5, 1.)
        a, b = A / Tc, B / Tc
        self.a, self.b = a / cont(a), b / cont(b)
        self.gA, self.gB = noise2(self.a), noise2(self.b)
        self.a, self.b = lowpass(self.a, self.b)
        dep = np.maximum(1 - minimum_filter1d(Tc, DIL), 0)
        self.wt = 1 / (1 + (dep / KT) ** 2); self.wc = 1 / (1 + (dep / .01) ** 2)
        self.S = Shifter(self.a); self.f = self.S.f
        self.X = np.polynomial.chebyshev.chebvander(2 * x / n - 1, 3)
        self.rob = np.ones(n)

    def weights(self, v, s):
        u = self.x - v
        var = self.gB * np.maximum(self.b, .05) + self.gA * np.maximum(s, .05)
        return self.wt * np.interp(u, self.x, self.wt) * taper(u, self.n) / var, var

    def chi2(self, vs):
        n, x = self.n, self.x
        vs = np.atleast_1d(vs)
        ph = np.exp(-2j * np.pi * self.f[None] * vs[:, None]) * self.S.F[None]
        Sh = np.fft.irfft(ph, 2 * n, axis=1)[:, :n] + self.S.a0 + self.S.sl * (x[None] - vs[:, None])
        out = []
        for v, s in zip(vs, Sh):
            w, _ = self.weights(v, s); w = w * self.rob
            M = self.X * s[:, None]; Mw = M * w[:, None]
            c = np.linalg.solve(Mw.T @ M + 1e-12 * np.eye(M.shape[1]), Mw.T @ self.b)
            out.append(float(((self.b - M @ c) ** 2 * w).sum() / max(w.sum(), 1e-30)))
        return np.array(out)

    def gn(self, v, it=25):
        X, b = self.X, self.b; k = X.shape[1]
        for _ in range(it):
            s, ds = self.S(v); w, var = self.weights(v, s); w = w * self.rob
            M = X * s[:, None]; Mw = M * w[:, None]
            c = np.linalg.solve(Mw.T @ M + 1e-12 * np.eye(k), Mw.T @ b); P = X @ c
            J = np.c_[M, -P * ds]; Jw = J * w[:, None]
            st = float(np.clip(np.linalg.solve(Jw.T @ J + 1e-12 * np.eye(k + 1), Jw.T @ (b - P * s))[-1], -.5, .5)); v += st
            if abs(st) < 2e-5: break
        self.P, self.s, self.var = P, s, var
        return v


def estimate(A, B, T):
    F = Fit(A, B, T)
    best = None; wt = F.wt; F.wt = F.wc
    G = np.concatenate([p + np.arange(-1.5, 1.51, .25) for p in ccf_peaks(F.a, F.b, F.wt, F.wt)])
    v = F.gn(G[np.argmin(F.chi2(G))]); F.wt = wt; v = F.gn(v)
    for _ in range(NROB):
        w, _ = F.weights(v, F.s); m = w > 0
        z = (F.b - F.P * F.s) * np.sqrt(w)
        sg = 1.4826 * np.median(np.abs(z[m])) + 1e-12
        F.rob = 1 / (1 + (z / (CR * sg)) ** 2) ** 2
        v = F.gn(v)
    return v * STEP
