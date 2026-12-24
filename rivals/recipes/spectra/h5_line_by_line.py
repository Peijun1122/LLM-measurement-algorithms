"""Line by line: a velocity for every stretch between two local maxima of the first spectrum, then a robust weighted mean."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import percentile_filter, gaussian_filter1d
STEP = 800.
def flat(S, w=201): return S / np.maximum(gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"), w / 3, mode="nearest"), 1e-9)
def cover(S, T):                                            # bridge the lines of the Earth's atmosphere (T below 1) with a straight line; leave the window alone if little else is left
    g = np.convolve(T < .995, np.ones(5), "same") == 0
    return np.interp(np.arange(len(S)), np.flatnonzero(g), S[g]) if g.mean() > .35 else S
def estimate(A, B, T):
    A, B = cover(A, T), cover(B, T)
    n = len(A); a, b = flat(A), flat(B); p, q = 1 - a, 1 - b; p, q = p - p.mean(), q - q.mean(); c = np.fft.irfft(np.conj(np.fft.rfft(p, 2 * n)) * np.fft.rfft(q, 2 * n), 2 * n); L = np.arange(-90, 91); v = float(L[(c[L] / (1 - np.abs(L) / n)).argmax()]); x = np.arange(n, dtype=float); f = CubicSpline(x, a); g = f.derivative(); s = gaussian_filter1d(a, 1.5); k = np.flatnonzero((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:])) + 1; k = np.r_[0, k, n]
    for _ in range(10):
        T, D = f(x - v), -g(x - v); ok = (x - v >= 2) & (x - v <= n - 3); e = np.maximum(b + np.abs(T), .05); m, w = [], []
        for i, j in zip(np.round(k[:-1] + v).astype(int), np.round(k[1:] + v).astype(int)):
            i, j = max(i, 0), min(j, n)
            if j - i < 5 or not ok[i:j].all(): continue
            t, d, y, u = T[i:j], D[i:j], b[i:j], 1 / e[i:j]; M = np.c_[t, d] * np.sqrt(u)[:, None]; H = M.T @ M; z = np.linalg.solve(H + 1e-12 * np.eye(2), M.T @ ((y - t) * np.sqrt(u))); m.append(z[1]); w.append(H[1, 1] - H[0, 1] ** 2 / H[0, 0])
        if len(m) < 2: return v * STEP
        m, w = np.array(m), np.maximum(np.array(w), 1e-12); o = np.median(m); sd = np.sqrt(w) * (m - o); sg = 1.4826 * np.median(np.abs(sd)) + 1e-12; r = w / (1 + (sd / (2.5 * sg)) ** 2); s = float(np.clip((r * m).sum() / r.sum(), -2, 2)); v += s
        if abs(s) < 1e-5: break
    return v * STEP
