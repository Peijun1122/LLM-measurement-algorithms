import numpy as np
def estimate(L, R):
    """Zero-mean normalised cross-correlation of the central 21 x 21 pixels, parabola through the peak."""
    h = 10; a = L[32 - h:33 + h, 32 - h:33 + h].astype(float); a = a - a.mean(); na = np.sqrt((a * a).sum()) + 1e-9; s = []
    for d in range(0, 65):
        c = 96 - d; b = R[32 - h:33 + h, c - h:c + h + 1].astype(float); b = b - b.mean(); s.append((a * b).sum() / (na * (np.sqrt((b * b).sum()) + 1e-9)))
    s = np.array(s); k = int(s.argmax()); q = 0. if k in (0, 64) else .5 * (s[k - 1] - s[k + 1]) / (s[k - 1] - 2 * s[k] + s[k + 1] - 1e-12)
    return float(k + np.clip(q, -.5, .5))
