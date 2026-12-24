import numpy as np

_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)

def _census(I):
    h, w = I.shape
    P = np.pad(I, 1, mode="edge")
    C = P[1:1 + h, 1:1 + w]
    code = np.zeros((h, w), dtype=np.uint8)
    bit = 1
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            N = P[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            code |= ((N > C).astype(np.uint8) << (bit - 1))
            bit += 1
    return code

def estimate(L, R):
    L = np.asarray(L, dtype=np.float32)
    R = np.asarray(R, dtype=np.float32)

    cL = _census(L)
    cR = _census(R)

    y0, y1 = 8, 57
    x0, x1 = 8, 57
    A = cL[y0:y1, x0:x1]

    costs = np.empty(61, dtype=np.float64)
    for d in range(61):
        s = 64 - d
        B = cR[y0:y1, x0 + s:x1 + s]
        costs[d] = _POP[(A ^ B)].mean()

    d = int(np.argmin(costs))

    # Sub-pixel refinement with a parabola on the cost curve.
    if 0 < d < 60:
        c0, c1, c2 = costs[d - 1], costs[d], costs[d + 1]
        denom = c0 - 2.0 * c1 + c2
        if abs(denom) > 1e-12:
            return float(d + 0.5 * (c0 - c2) / denom)

    return float(d)
