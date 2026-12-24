"""Line-mask correlation as in the standard spectrograph pipelines: the mask holds the centres of the lines of the first spectrum, weighted by depth; the correlation of each spectrum is fitted with a Gaussian; difference of the two centres."""
import numpy as np
from scipy.ndimage import percentile_filter, gaussian_filter1d
from scipy.optimize import curve_fit
STEP = 800.
def flat(S, w=201): return S / np.maximum(gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"), w / 3, mode="nearest"), 1e-9)
def centre(L, q):
    i = int(q.argmax()); s = np.s_[max(0, i - 8):i + 9]; l, y = L[s], q[s]; g = lambda x, a, m, w, c: a * np.exp(-(x - m) ** 2 / (2 * w * w)) + c
    try: p, _ = curve_fit(g, l, y, (np.ptp(y), L[i], 3.5, y.min()), maxfev=400); return p[1] if abs(p[1] - L[i]) < 3 else L[i]
    except Exception: return float(L[i])
def cover(S, T):                                            # bridge the lines of the Earth's atmosphere (T below 1) with a straight line; leave the window alone if little else is left
    g = np.convolve(T < .995, np.ones(5), "same") == 0
    return np.interp(np.arange(len(S)), np.flatnonzero(g), S[g]) if g.mean() > .35 else S
def estimate(A, B, T):
    A, B = cover(A, T), cover(B, T)
    a, b = flat(A), flat(B); s = gaussian_filter1d(a, 1.); i = np.flatnonzero((s[1:-1] < s[:-2]) & (s[1:-1] <= s[2:]) & (s[1:-1] < .95)) + 1
    if len(i) < 2: return 0.
    d = s[i - 1] - 2 * s[i] + s[i + 1]; c = i + np.where(d > 0, .5 * (s[i - 1] - s[i + 1]) / np.where(d > 0, d, 1), 0.); w = 1 - s[i]; x = np.arange(len(a)); out = []
    for q, R in ((a, 12), (b, 90)): L = np.arange(-R, R + 1); P = c[None] + L[:, None]; ok = (P >= 0) & (P <= len(a) - 1); C = (np.interp(P, x, 1 - q) * ok * w).sum(1) / np.maximum((ok * w).sum(1), 1e-9); out.append(centre(L.astype(float), C))
    return (out[1] - out[0]) * STEP
