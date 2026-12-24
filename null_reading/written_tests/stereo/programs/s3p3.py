import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# popcount lookup table for 16-bit chunks
_BITS = np.arange(16, dtype=np.uint32)
_TBL = (((np.arange(65536, dtype=np.uint32)[:, None] >> _BITS[None, :]) & 1)
        .sum(axis=1)).astype(np.uint8)


def _census(P, r0, r1, c0, c1):
    """Census bits of P (already padded by 2) for rows r0:r1, cols c0:c1."""
    cen = P[r0 + 2:r1 + 2, c0 + 2:c1 + 2]
    nr, nc = cen.shape
    out = np.zeros((nr, nc), dtype=np.uint32)
    bit = 0
    for di in (-2, -1, 0, 1, 2):
        for dj in (-2, -1, 0, 1, 2):
            if di == 0 and dj == 0:
                continue
            nb = P[r0 + 2 + di:r1 + 2 + di, c0 + 2 + dj:c1 + 2 + dj]
            out |= ((nb > cen).astype(np.uint32) << np.uint32(bit))
            bit += 1
    return out


def estimate(L, R):
    L = np.asarray(L, dtype=np.float32)
    R = np.asarray(R, dtype=np.float32)

    # pad by 2 (replicate) so 5x5 neighbourhoods are available
    Lp = np.pad(L, 2, mode='edge')
    Rp = np.pad(R, 2, mode='edge')

    r0, r1 = 20, 45
    c0, c1 = 20, 45
    Lc = _census(Lp, r0, r1, c0, c1)          # (25, 25)

    # disparity 0..60 -> R window start column 84-d, in [24, 84]
    Rc = _census(Rp, r0, r1, 24, 109)         # (25, 85)

    win = sliding_window_view(Rc, 25, axis=1)  # (25, 61, 25): rows, pos, cols
    X = win ^ Lc[:, None, :]                   # (25, 61, 25)

    X16 = np.ascontiguousarray(X).view(np.uint16)
    ham = _TBL[X16].sum(axis=-1).sum(axis=0).astype(np.float64)  # (61,)

    k = int(np.argmin(ham))
    delta = 0.0
    if 0 < k < ham.size - 1:
        a, b, c = ham[k - 1], ham[k], ham[k + 1]
        den = a - 2.0 * b + c
        if den > 1e-9:
            delta = 0.5 * (a - c) / den
            delta = max(-0.5, min(0.5, delta))
    return float(60.0 - (k + delta))
