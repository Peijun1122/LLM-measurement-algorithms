"""Least-squares fit of B against A shifted by an exact Fourier (band-limited) shift, times a smooth continuum ratio.
Atmosphere divided out, deep atmospheric pixels masked in both frames, Huber weights against artefacts."""
import numpy as np
from scipy.ndimage import percentile_filter, gaussian_filter1d, binary_dilation
STEP = 800.
KT = 40.
SM = 1.0
N = 1024


def flat(S, w=201):
    return S / np.maximum(gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"), w / 3, mode="nearest"), 1e-9)


def bridge(S, good):
    x = np.arange(len(S))
    if good.all() or good.sum() < 10:
        return S.copy()
    return np.where(good, S, np.interp(x, x[good], S[good]))


def starts(a, b, ga, gb, K=5):
    n = len(a)
    p = (1 - flat(a)) * ga
    q = (1 - flat(b)) * gb
    p = p - (p.sum() / max(ga.sum(), 1e-9)) * ga
    q = q - (q.sum() / max(gb.sum(), 1e-9)) * gb
    R = lambda u, w: np.fft.irfft(np.conj(np.fft.rfft(u, 2 * n)) * np.fft.rfft(w, 2 * n), 2 * n)
    c = R(p, q)
    gA, gB = ga, gb
    ea = R(p * p, gB)          # energy of p inside the overlap
    eb = R(gA, q * q)          # energy of q inside the overlap
    L = np.arange(-90, 91)
    cc = c[L] / np.sqrt(np.maximum(ea[L] * eb[L], 1e-20))
    pk = [i for i in range(1, len(L) - 1) if cc[i] >= cc[i - 1] and cc[i] >= cc[i + 1]]
    pk = sorted(pk, key=lambda i: -cc[i])[:K]
    out = []
    for i in pk:
        d = cc[i - 1] - 2 * cc[i] + cc[i + 1]
        out.append(L[i] + (.5 * (cc[i - 1] - cc[i + 1]) / d if d < 0 else 0.))
    return out or [0.]


class Shifter:
    def __init__(self, a):
        n = len(a)
        self.n = n
        x = np.arange(n)
        a0, a1 = a[:6].mean(), a[-6:].mean()
        self.lin = lambda t: a0 + (a1 - a0) * t / (n - 1)
        r = a - self.lin(x)
        r = np.r_[r, -r[::-1]]   # odd extension: continuous, period 2n
        self.F = np.fft.rfft(r)
        self.k = 2 * np.pi * np.fft.rfftfreq(2 * n)

    def __call__(self, v):
        n = self.n
        x = np.arange(n)
        ph = self.F * np.exp(-1j * self.k * v)
        s = np.fft.irfft(ph, 2 * n)[:n] + self.lin(x - v)
        d = np.fft.irfft(ph * (1j * self.k), 2 * n)[:n] + (self.lin(1.) - self.lin(0.))
        return s, d  # value and derivative wrt x at x-v


def estimate(A, B, T):
    n = len(A)
    x = np.arange(n, dtype=float)
    Tc = np.clip(T, .3, 1.)
    a = A / Tc
    b = B / Tc
    good = None
    for thr in (.9, .7, .5, .3):
        bad = binary_dilation(T < thr, iterations=1)
        if bad.mean() < .4:
            good = ~bad
            break
    if good is None:
        good = np.ones(n, bool)
    a = bridge(a, good)
    b = bridge(b, good)
    a = gaussian_filter1d(a, SM, mode="nearest")
    b = gaussian_filter1d(b, SM, mode="nearest")
    tw = np.clip(T, 0, 1) ** KT * good
    if np.mean(tw) < .3:
        tw = good.astype(float)
    sh = Shifter(a)
    lt = np.log(np.clip(T, .3, 1.)) if T.min() < .99 else None
    deg = 4
    X = np.polynomial.chebyshev.chebvander(2 * x / n - 1, deg)
    gm = tw
    best = None
    for v0 in starts(a, b, tw, tw):
        v, q = fit(v0, a, b, sh, X, x, gm, good, 4, False, lt)
        if best is None or q < best[1]:
            best = (v, q)
    v1 = float(fit(best[0], a, b, sh, X, x, gm, good, 15, True, lt)[0])
    v2 = float(fit(-v1, b, a, Shifter(b), X, x, gm, good, 15, True, lt)[0])
    return .5 * (v1 - v2) * STEP


def fit(v, a, b, sh, X, x, gm, good, nit, robust, lt=None):
    n = len(a)
    hub = np.ones(n)
    q = np.inf
    for it in range(nit):
        s, ds = sh(v)
        gA = np.interp(x - v, x, gm, left=0, right=0)
        ok = gA * gm * ((x - v >= 1) & (x - v <= n - 2))
        M = X * s[:, None]
        if lt is not None:
            M = np.c_[M, s * lt, s * np.interp(x - v, x, lt)]
        w0 = ok / np.maximum(b, .05)
        w = w0 * hub
        sw = np.sqrt(w)
        c = np.linalg.lstsq(M * sw[:, None], b * sw, rcond=None)[0]
        mod = M @ c
        P = mod / np.where(np.abs(s) > 1e-6, s, 1e-6)
        J = np.c_[M, -P * ds]
        r = b - mod
        step = np.linalg.lstsq(J * sw[:, None], r * sw, rcond=None)[0][-1]
        step = float(np.clip(step, -2, 2))
        v += step
        q = float((w * r * r).sum() / max(w.sum(), 1e-12))
        if robust and it >= 3:
            z = r * np.sqrt(w0)
            if lt is not None:
                sg = 1.4826 * np.median(np.abs(z[ok > .3])) + 1e-12
                u = np.abs(z) / sg
                hub = np.where(u < 3, 1., 3 / np.maximum(u, 1e-9)) ** 2
            else:
                sg = np.percentile(np.abs(z[ok > .3]), 84) + 1e-12
                u = np.abs(z) / sg
                hub = np.where(u < 4, 1., 4 / np.maximum(u, 1e-9)) ** 2
        if abs(step) < 1e-6 and it > 6:
            break
    return v, q
