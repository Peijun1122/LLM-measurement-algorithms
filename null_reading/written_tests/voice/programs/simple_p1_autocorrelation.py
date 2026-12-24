import numpy as np
def estimate(x):
    """Autocorrelation of the centred window divided by that of the window function (Boersma's correction), highest peak between 65 and 400 Hz."""
    n = len(x); w = np.hanning(n); y = (x - x.mean()) * w; m = 4096; r = np.fft.irfft(np.abs(np.fft.rfft(y, m)) ** 2)[:300]; q = np.fft.irfft(np.abs(np.fft.rfft(w, m)) ** 2)[:300]; r = r / (r[0] + 1e-12) / (q / q[0]); k = np.arange(40, 247); p = k[(r[k] > r[k - 1]) & (r[k] >= r[k + 1])]
    if len(p) == 0: return 16000. / float(k[np.argmax(r[k])])
    b = p[np.argmax(r[p])]; d = .5 * (r[b - 1] - r[b + 1]) / (r[b - 1] - 2 * r[b] + r[b + 1] - 1e-12); return float(16000. / (b + np.clip(d, -.5, .5)))
