"""Plain cross-correlation of the two continuum-normalised spectra, parabola through the peak."""
import numpy as np
from scipy.ndimage import percentile_filter, gaussian_filter1d
STEP = 800.
def flat(S, w=201): return S / np.maximum(gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"), w / 3, mode="nearest"), 1e-9)
def cover(S, T):                                            # bridge the lines of the Earth's atmosphere (T below 1) with a straight line; leave the window alone if little else is left
    g = np.convolve(T < .995, np.ones(5), "same") == 0
    return np.interp(np.arange(len(S)), np.flatnonzero(g), S[g]) if g.mean() > .35 else S
def estimate(A, B, T):
    A, B = cover(A, T), cover(B, T)
    n = len(A); a, b = 1 - flat(A), 1 - flat(B); h = np.hanning(n) ** .25; a, b = (a - a.mean()) * h, (b - b.mean()) * h; c = np.fft.irfft(np.conj(np.fft.rfft(a, 2 * n)) * np.fft.rfft(b, 2 * n), 2 * n); L = np.arange(-90, 91); q = c[L] / (1 - np.abs(L) / n); i = int(np.clip(q.argmax(), 1, len(L) - 2)); d = q[i - 1] - 2 * q[i] + q[i + 1]
    return (L[i] + (.5 * (q[i - 1] - q[i + 1]) / d if d < 0 else 0.)) * STEP
