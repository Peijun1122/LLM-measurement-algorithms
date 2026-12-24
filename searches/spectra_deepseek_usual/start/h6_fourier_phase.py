"""Slope of the phase of the cross-spectrum after a whole-pixel start, weighted by the cross-power."""
import numpy as np
from scipy.ndimage import percentile_filter, gaussian_filter1d
STEP = 800.
def flat(S, w=201): return S / np.maximum(gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"), w / 3, mode="nearest"), 1e-9)
def cover(S, T):                                            # bridge the lines of the Earth's atmosphere (T below 1) with a straight line; leave the window alone if little else is left
    g = np.convolve(T < .995, np.ones(5), "same") == 0
    return np.interp(np.arange(len(S)), np.flatnonzero(g), S[g]) if g.mean() > .35 else S
def estimate(A, B, T):
    A, B = cover(A, T), cover(B, T)
    n = len(A); a, b = 1 - flat(A), 1 - flat(B); p, q = a - a.mean(), b - b.mean(); c = np.fft.irfft(np.conj(np.fft.rfft(p, 2 * n)) * np.fft.rfft(q, 2 * n), 2 * n); L = np.arange(-90, 91); s = int(L[(c[L] / (1 - np.abs(L) / n)).argmax()]); i, j = max(0, s), min(n, n + s); p, q = a[i - s:j - s], b[i:j]; h = np.hanning(len(p)); P, Q = np.fft.rfft((p - p.mean()) * h), np.fft.rfft((q - q.mean()) * h); X = np.conj(P) * Q; k = 2 * np.pi * np.arange(len(X)) / len(p); u = (k > .02) & (k < 1.6); w = np.abs(X) * u; d = 0.
    for _ in range(8): r = np.angle(X * np.exp(1j * k * d)); d -= (w * k * r).sum() / max((w * k * k).sum(), 1e-12)
    return (s + d) * STEP
