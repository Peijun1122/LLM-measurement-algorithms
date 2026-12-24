"""r20 (ablation): r18 without the false-emission / spike masks.
r18: r16 with the Gaussian low-pass widened from 0.8 to 1.0 px.
r16: r15 made faster: reverse direction reuses the prepared spectra, joint Gauss-Newton step for continuum,
atmosphere strengths and v (one solve per iteration), no extra pass after adding the ripple.
r15: r14 + periodic ripple in the ratio of the two nights (found in the residual periodogram at 45-200 px, up to two
frequencies, each as cos, sin and their linear drift) joins the continuum ratio P; in both directions.
r14: r11 with softer robust re-weighting (6 MAD instead of 3).
r11: r10 run both ways (B against shifted A, and A against shifted B started at -v) and the two answers averaged:
the template noise and the edge handling are then symmetric between the nights. 2 robust passes each.
r10: r09 + pixels where a night rises above its continuum inside atmosphere lines (the atmosphere line is weaker
than T says, so dividing by T makes a false emission bump), or far above it anywhere (spikes), get zero weight in that
night's own frame.
r09: r08 made faster (vectorised chi^2 grid, 5 grid points per peak, looser GN stop) and the B-frame window edges
tapered over 16 px, so lines leaving the window fade out smoothly instead of being cut.
r08: r05/tmp_c_n0 fit (divide by T, low-pass 0.8 px, sinc-shift template fit B = P(x) A(x - v), photon weights,
masked NCC start, chi^2 grid, GN, robust passes) plus a fitted strength for every atmosphere line in each night:
B(x) = P(x) A*(x - v) (1 + sum_k eB_k L_k(x) - sum_k eA_k L_k(x - v)),  L_k = log T on the k-th group of atmosphere lines.
The depth of atmosphere lines changes from night to night (water vapour, airmass) and differs from line group to line group;
fitting it removes the residuals that otherwise sit still in the pixel frame and pull the answer."""
import numpy as np
from scipy.ndimage import percentile_filter, gaussian_filter1d, minimum_filter1d, maximum_filter1d, label

STEP = 800.
NOCONT, DEG = 1, 3
KMAX, LAM = 3, 1.
TW, TB = 8, 16
EMS, EMT, EMX = .6, 1e9, 1e9
KT = .1
NROB, CR = 2, 6
NRIP, RSIG, NRC = 2, 20, 4

MODE, SIG, DIL = "g", 1.0, 5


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


def taper(u, n, w=None):
    w = TW if w is None else w
    return np.clip(np.minimum(u, n - 1 - u) / w, 0, 1)


class Fit:
    def __init__(self, A, B, T):
        n = len(A); self.n = n; self.x = x = np.arange(n, dtype=float)
        Tc = np.clip(T, .5, 1.)
        a, b = A / Tc, B / Tc
        ka, kb = cont(a), cont(b)
        self.a, self.b = a / np.median(a), b / np.median(b)
        self.ca, self.cb = lowpass(a / ka, b / kb)
        self.gA, self.gB = noise2(self.a), noise2(self.b)
        self.a, self.b = lowpass(self.a, self.b)
        dep = np.maximum(1 - minimum_filter1d(Tc, DIL), 0)
        wt = 1 / (1 + (dep / KT) ** 2); wc = 1 / (1 + (dep / .01) ** 2)
        near = minimum_filter1d(Tc, 7) < .995
        def good(c, g):
            e = (c - 1) / (np.sqrt(g) * EMS)
            return ~maximum_filter1d((near & (e > EMT)) | (e > EMX), 7)
        gA, gB = good(self.ca, self.gA), good(self.cb, self.gB)
        self.wtA, self.wt, self.wcA, self.wc = wt * gA, wt * gB, wc * gA, wc * gB
        self.S = Shifter(self.a); self.f = self.S.f
        self.X = np.polynomial.chebyshev.chebvander(2 * x / n - 1, DEG); self.X0 = self.X.copy()
        self.rob = np.ones(n); self.tb = taper(x, n, TB) if TB > 0 else np.ones(n)
        Lg = np.log(Tc); Lg = lowpass(Lg, Lg)[0] if SIG > 0 else Lg
        Lg = np.minimum(Lg, 0)
        lab, K = label(minimum_filter1d(Tc, 7) < .995)
        if K:
            c = np.bincount(lab, x, K + 1)[1:] / np.maximum(np.bincount(lab, None, K + 1)[1:], 1)
            # merge into at most KMAX groups of neighbouring lines
            edges = np.linspace(0, n, min(K, KMAX) + 1); g = np.searchsorted(edges, c, side="right") - 1
            grp = np.where(lab > 0, g[np.maximum(lab - 1, 0)], -1)
            self.L = [np.where(grp == j, Lg, 0.) for j in np.unique(g)]
        else:
            self.L = []
        self.dL = [np.gradient(l) for l in self.L]

    def swapped(self):
        import copy
        R = copy.copy(self)
        R.a, R.b, R.ca, R.cb, R.gA, R.gB = self.b, self.a, self.cb, self.ca, self.gB, self.gA
        R.wtA, R.wt, R.wcA, R.wc = self.wt, self.wtA, self.wc, self.wcA
        R.S = Shifter(R.a); R.X = self.X0.copy(); R.rob = np.ones(self.n)
        return R

    def weights(self, v, s):
        u = self.x - v
        var = self.gB * np.maximum(self.b, .05) + self.gA * np.maximum(s, .05)
        return self.wt * np.interp(u, self.x, self.wtA) * taper(u, self.n) * self.tb / var, var

    def chi2(self, vs):
        n, x = self.n, self.x
        vs = np.atleast_1d(vs)
        ph = np.exp(-2j * np.pi * self.f[None] * vs[:, None]) * self.S.F[None]
        Sh = np.fft.irfft(ph, 2 * n, axis=1)[:, :n] + self.S.a0 + self.S.sl * (x[None] - vs[:, None])
        U = x[None] - vs[:, None]
        WA = np.array([np.interp(u, x, self.wtA) for u in U])
        var = self.gB * np.maximum(self.b, .05)[None] + self.gA * np.maximum(Sh, .05)
        W = self.wt[None] * WA * np.clip(np.minimum(U, n - 1 - U) / TW, 0, 1) * self.tb[None] / var * self.rob[None]
        M = self.X[None] * Sh[:, :, None]                      # G x n x k
        Mw = M * W[:, :, None]
        H = np.einsum('gnk,gnl->gkl', Mw, M) + 1e-12 * np.eye(M.shape[2])[None]
        c = np.linalg.solve(H, np.einsum('gnk,n->gk', Mw, self.b)[:, :, None])[:, :, 0]
        r = self.b[None] - np.einsum('gnk,gk->gn', M, c)
        return (r * r * W).sum(1) / np.maximum(W.sum(1), 1e-30)

    def gn(self, v, it=25, tel=True):
        X, b, x = self.X, self.b, self.x; k0 = X.shape[1]
        K = len(self.L) if tel else 0
        LB = np.array(self.L[:K]).T if K else None
        c = None
        for _ in range(it):
            s, ds = self.S(v); w, var = self.weights(v, s); w = w * self.rob
            if K:
                LA = np.array([np.interp(x - v, x, l) for l in self.L[:K]]).T; dLA = np.array([np.interp(x - v, x, l) for l in self.dL[:K]]).T
                M = np.concatenate([X * s[:, None], LB * s[:, None], -LA * s[:, None]], axis=1)
            else:
                M = X * s[:, None]
            k = M.shape[1]; R = np.zeros(k + 1); R[k0:k] = LAM; R += 1e-12
            if c is None:
                Mw = M * w[:, None]; c = np.linalg.solve(Mw.T @ M + np.diag(R[:k]), Mw.T @ b)
            P = X @ c[:k0]
            if K:
                eB, eA = c[k0:k0 + K], c[k0 + K:]
                dv = -ds * (P + LB @ eB - LA @ eA) + s * (dLA @ eA)
            else:
                dv = -ds * P
            J = np.c_[M, dv]; Jw = J * w[:, None]
            r = b - M @ c
            dlt = np.linalg.solve(Jw.T @ J + np.diag(R), Jw.T @ r - R[:k].tolist() + [0] if False else Jw.T @ r - np.r_[R[:k] * c * (R[:k] > 1e-6), 0.])
            c = c + dlt[:k]; st = float(np.clip(dlt[-1], -.5, .5)); v += st
            if abs(st) < 1e-4: break
        self.P, self.s, self.var, self.res = X @ c[:k0], s, var, b - M @ c
        return v


def refine(F, v):
    for _ in range(NROB):
        w, _ = F.weights(v, F.s); m = w > 0
        z = F.res * np.sqrt(w)
        sg = 1.4826 * np.median(np.abs(z[m])) + 1e-12
        F.rob = 1 / (1 + (z / (CR * sg)) ** 2) ** 2
        v = F.gn(v)
    return v


def add_ripple(F, v):
    """a periodic ripple (50-200 px) in the ratio of the two nights, found in the residuals, joins the continuum ratio P"""
    w, _ = F.weights(v, F.s); m = w > 0
    r = F.res / np.maximum(F.s, .2); r = np.where(m, r - r[m].mean(), 0.)
    for _ in range(NRIP):
        P = np.abs(np.fft.rfft(r, 4096)) ** 2; f = np.fft.rfftfreq(4096)
        band = (f > 1 / 200.) & (f < 1 / 45.); hb = (f > .15) & (f < .3)
        j = np.argmax(np.where(band, P, 0)); 
        if P[j] < RSIG * np.median(P[hb]): break
        f0 = f[j]; x = F.x; t = 2 * x / F.n - 1; c, s = np.cos(2 * np.pi * f0 * x), np.sin(2 * np.pi * f0 * x)
        cols = [c, s, t * c, t * s][:NRC]
        F.X = np.c_[F.X, np.array(cols).T]
        # remove this component from r for a possible second frequency
        M = np.array(cols).T * m[:, None]; r = r - M @ np.linalg.lstsq(M, r, rcond=None)[0]


def estimate(A, B, T):
    F = Fit(A, B, T)
    wt, wtA = F.wt, F.wtA; F.wt, F.wtA = F.wc, F.wcA
    G = np.concatenate([p + np.arange(-1., 1.01, .5) for p in ccf_peaks(F.ca, F.cb, F.wtA, F.wt)])
    v = F.gn(G[np.argmin(F.chi2(G))], tel=False); F.wt, F.wtA = wt, wtA; v = F.gn(v)
    R = F.swapped()
    add_ripple(F, v); v = refine(F, v)
    u = R.gn(-v); add_ripple(R, u); u = refine(R, u)
    return .5 * (v - u) * STEP
