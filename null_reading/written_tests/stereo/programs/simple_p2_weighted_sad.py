import numpy as np
def estimate(L, R):
    """Sum of absolute differences over 41 x 41 pixels with Gaussian weights, after removal of the mean; parabola through the minimum."""
    h = 20; y, x = np.mgrid[-h:h + 1, -h:h + 1]; w = np.exp(-(x * x + y * y) / (2 * 9. ** 2)); w /= w.sum(); a = L[32 - h:33 + h, 32 - h:33 + h].astype(float); a = a - (w * a).sum(); s = []
    for d in range(0, 65):
        c = 96 - d; lo, hi = c - h, c + h + 1; b = R[32 - h:33 + h, lo:min(hi, 129)].astype(float); ww = w[:, :b.shape[1]]; aa = a[:, :b.shape[1]]; b = b - (ww * b).sum() / ww.sum(); s.append((ww * np.abs(aa - b)).sum() / ww.sum())
    s = np.array(s); k = int(s.argmin()); q = 0. if k in (0, 64) else .5 * (s[k - 1] - s[k + 1]) / (s[k - 1] - 2 * s[k] + s[k + 1] + 1e-12)
    return float(k + np.clip(q, -.5, .5))
