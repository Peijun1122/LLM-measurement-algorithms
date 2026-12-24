import numpy as np

def estimate(L, R):
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)

    # Interior window around the centre, avoiding the patch border.
    y0, y1 = 10, 55
    x0, x1 = 10, 55
    A = L[y0:y1, x0:x1]
    A0 = A - A.mean()
    na = np.sqrt(np.sum(A0 * A0)) + 1e-9

    scores = np.empty(61, dtype=np.float64)
    for d in range(61):
        s = 64 - d
        B = R[y0:y1, x0 + s:x1 + s]
        B0 = B - B.mean()
        nb = np.sqrt(np.sum(B0 * B0)) + 1e-9
        scores[d] = np.sum(A0 * B0) / (na * nb)

    d = int(np.argmax(scores))

    # Sub-pixel refinement by fitting a parabola through the peak.
    if 0 < d < 60:
        c0, c1, c2 = scores[d - 1], scores[d], scores[d + 1]
        denom = c0 - 2.0 * c1 + c2
        if abs(denom) > 1e-12:
            return float(d + 0.5 * (c0 - c2) / denom)

    return float(d)
