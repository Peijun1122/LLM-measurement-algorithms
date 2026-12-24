"""Least-squares fit of B against A shifted by an exact Fourier (band-limited) shift, times a smooth continuum ratio.
Atmosphere divided out, deep atmospheric pixels masked in both frames, Huber weights against artefacts."""
import numpy as np
from scipy.ndimage import percentile_filter, gaussian_filter1d, binary_dilation
STEP = 800.
N = 1024


def flat(S, w=201):
    return S / np.maximum(gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"), w / 3, mode="nearest"), 1e-9)


def bridge(S, good):
    x = np.arange(len(S))
    if good.all() or good.sum() < 10:
        return S.copy()
    return np.where(good, S, np.interp(x, x[good], S[good]))


def start(a, b, ga, gb):
    n = len(a)
    p = (1 - flat(a)) * ga
    q = (1 - flat(b)) * gb
    p = p - p[ga].mean() * ga
    q = q - q[gb].mean() * gb
    c = np.fft.irfft(np.conj(np.fft.rfft(p, 2 * n)) * np.fft.rfft(q, 2 * n), 2 * n)
    L = np.arange(-90, 91)
    cc = c[L] / (1 - np.abs(L) / n)
    i = int(np.clip(cc.argmax(), 1, len(L) - 2))
    d = cc[i - 1] - 2 * cc[i] + cc[i + 1]
    return L[i] + (.5 * (cc[i - 1] - cc[i + 1]) / d if d < 0 else 0.)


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
    for thr in (.97, .9, .7, .4):
        bad = binary_dilation(T < thr, iterations=2)
        if bad.mean() < .5:
            good = ~bad
            break
    if good is None:
        good = np.ones(n, bool)
    a = bridge(a, good)
    b = bridge(b, good)
    v = start(a, b, good, good)
    sh = Shifter(a)
    deg = 4
    X = np.polynomial.chebyshev.chebvander(2 * x / n - 1, deg)
    gm = good.astype(float)
    hub = np.ones(n)
    for it in range(15):
        s, ds = sh(v)
        gA = np.interp(x - v, x, gm, left=0, right=0) > .999
        ok = gA & good & (x - v >= 1) & (x - v <= n - 2)
        M = X * s[:, None]
        w0 = ok / np.maximum(b, .05)
        w = w0 * hub
        sw = np.sqrt(w)
        c = np.linalg.lstsq(M * sw[:, None], b * sw, rcond=None)[0]
        P = X @ c
        J = np.c_[M, -P * ds]
        r = b - P * s
        step = np.linalg.lstsq(J * sw[:, None], r * sw, rcond=None)[0][-1]
        step = float(np.clip(step, -2, 2))
        v += step
        if it >= 3:
            z = r * np.sqrt(w0)
            sg = 1.4826 * np.median(np.abs(z[ok])) + 1e-12
            u = np.abs(z) / sg
            hub = np.where(u < 3, 1., 3 / np.maximum(u, 1e-9)) ** 2
        if abs(step) < 1e-6 and it > 6:
            break
    return float(v) * STEP
