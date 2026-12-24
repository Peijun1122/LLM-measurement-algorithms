import numpy as np
def _census(I):
    c = I[3:-3, 4:-4]; return np.stack([I[3 + j:I.shape[0] - 3 + j, 4 + i:I.shape[1] - 4 + i] < c for j in range(-3, 4) for i in range(-4, 5) if i or j])
def estimate(L, R):
    """Census transform (9 x 7), Hamming distance summed over 17 x 17 pixels, parabola through the minimum."""
    h = 8; A, B = _census(L.astype(float)), _census(R.astype(float)); a = A[:, 29 - h:30 + h, 28 - h:29 + h]; s = []
    for d in range(0, 65):
        c = 92 - d; s.append(float((a != B[:, 29 - h:30 + h, c - h:c + h + 1]).sum()) if c - h >= 0 and c + h + 1 <= B.shape[2] else np.inf)
    s = np.array(s); k = int(s.argmin()); q = 0. if k in (0, 64) or not np.isfinite(s[k - 1:k + 2]).all() else .5 * (s[k - 1] - s[k + 1]) / (s[k - 1] - 2 * s[k] + s[k + 1] + 1e-12)
    return float(k + np.clip(q, -.5, .5))
