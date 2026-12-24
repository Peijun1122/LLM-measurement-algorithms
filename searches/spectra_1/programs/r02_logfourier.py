"""Log-flux template fit with an exact Fourier shift of the first spectrum: log B(x) = log A(x-v) + poly(x); B is never interpolated.
Weights: photon noise of both spectra in log space, smooth tapers at the edges of both frames, smooth atmospheric-line suppression in both frames,
soft (Cauchy) down-weighting of outliers. Start from a high-passed log-flux cross-correlation."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
STEP, FLOOR, RAMP, DEG = 800., .05, 48., 4
def hp(y): return y - gaussian_filter1d(y, 12, mode="nearest")
def ramp(u, n):  # smooth taper: 0 outside [0, n-1], cosine rise over RAMP pixels
    t = np.clip(np.minimum(u, n - 1 - u) / RAMP, 0, 1); return np.sin(np.pi * t / 2) ** 2
def estimate(A, B, T):
    A = np.asarray(A, float); B = np.asarray(B, float); T = np.asarray(T, float); n = len(A); x = np.arange(n, dtype=float)
    Tc = np.clip(T, .1, 1); la, lb = np.log(np.maximum(A / Tc, FLOOR)), np.log(np.maximum(B / Tc, FLOOR))
    tm = np.exp(-((1 - Tc) / .02) ** 2); tm = np.minimum(tm, np.minimum(np.r_[tm[1:], 1], np.r_[1, tm[:-1]]))
    if tm.mean() < .4: tm = np.exp(-((1 - Tc) / .15) ** 2)
    # start
    h = ramp(x, n) * tm; p, q = hp(la) * h, hp(lb) * h; N = 2 * n
    c = np.fft.irfft(np.conj(np.fft.rfft(p, N)) * np.fft.rfft(q, N), N); L = np.arange(-95, 96); cc = c[L] / np.maximum(1 - np.abs(L) / n, .3); v = float(L[cc.argmax()])
    # Fourier representation of A (detrended, padded with a smooth bridge)
    t0 = la[0] + (la[-1] - la[0]) * x / (n - 1); r = la - t0; F = np.fft.rfft(np.r_[r, np.zeros(N - n)]) ; k = 2 * np.pi * np.fft.rfftfreq(N)
    # bridge: periodic padding would ring; we keep zero padding but A-frame taper kills the junctions
    sa, sb = np.exp(la), np.exp(lb); X = np.polynomial.chebyshev.chebvander(2 * x / n - 1, DEG); cpol = np.zeros(DEG + 1); u = np.ones(n)
    for it in range(14):
        ph = np.exp(-1j * k * v); S = np.fft.irfft(F * ph, N)[:n]; D = np.fft.irfft(1j * k * F * ph, N)[:n]
        y = x - v; Sa = S + la[0] + (la[-1] - la[0]) * y / (n - 1); Da = D + (la[-1] - la[0]) / (n - 1)
        wA = ramp(y, n) * np.interp(y, x, tm, left=0, right=0); wB = ramp(x, n) * tm
        var = 1 / np.maximum(sb, FLOOR) + 1 / np.maximum(np.interp(y, x, sa), FLOOR)
        w = wA * wB / var * u
        res = lb - Sa - X @ cpol
        J = np.c_[X, -Da]; sw = np.sqrt(w); s = np.linalg.lstsq(J * sw[:, None], res * sw, rcond=None)[0]
        cpol += s[:-1]; dv = float(np.clip(s[-1], -3, 3)); v += dv
        if it >= 3:
            z = (lb - Sa - X @ cpol) / np.sqrt(var); sg = 1.4826 * np.sqrt(np.sum(w * z * z) / np.sum(w) * np.sum(w) / np.sum(w)) + 1e-12
            sg = 1.4826 * np.median(np.abs(z[w > 0])) + 1e-12; u = 1 / (1 + (z / (3 * sg)) ** 2)
        if abs(dv) < 1e-6 and it > 6: break
    return v * STEP
