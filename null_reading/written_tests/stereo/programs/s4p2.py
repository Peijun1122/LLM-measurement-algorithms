import numpy as np
from scipy.ndimage import gaussian_filter

def estimate(L, R):
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    H, W = L.shape          # 65 x 65
    dmax = 60

    offs = [(-2, 0), (-1, -1), (-1, 0), (-1, 1),
            (0, -2), (0, -1), (0, 1), (0, 2)]

    def census(img):
        h, w = img.shape
        p = np.pad(img, 2, mode='edge')
        c = p[2:2 + h, 2:2 + w]
        code = np.zeros((h, w), dtype=np.uint16)
        for k, (dy, dx) in enumerate(offs):
            nb = p[2 + dy:2 + dy + h, 2 + dx:2 + dx + w]
            code |= ((nb > c).astype(np.uint16) << np.uint16(k))
        return code

    CL = census(L)          # (65, 65)
    CR = census(R)          # (65, 129)

    lut = np.array([bin(i).count('1') for i in range(256)], dtype=np.float64)

    # left column c matches right column c + (96 - 32) - d = c + 64 - d
    base = np.arange(W) + (64 - dmax)          # column indices for d = dmax
    cost = np.empty((dmax + 1, H, W), dtype=np.float64)
    for d in range(dmax + 1):
        idx = base + (dmax - d)                # = c + 64 - d
        idx = np.clip(idx, 0, CR.shape[1] - 1)
        JR = CR[:, idx]
        cost[d] = lut[(CL ^ JR).astype(np.uint8) & 0xFF]

    agg = np.empty_like(cost)
    for d in range(dmax + 1):
        agg[d] = gaussian_filter(cost[d], sigma=8.0, mode='nearest')

    cy, cx = H // 2, W // 2
    b = int(np.argmin(agg[:, cy, cx]))
    d = float(b)
    if 0 < b < dmax:
        s0 = agg[b - 1, cy, cx]
        s1 = agg[b, cy, cx]
        s2 = agg[b + 1, cy, cx]
        den = s0 + s2 - 2.0 * s1
        if den > 1e-9:
            delta = (s0 - s2) / (2.0 * den)
            d += float(np.clip(delta, -0.5, 0.5))

    return float(np.clip(d, 0.0, 60.0))
