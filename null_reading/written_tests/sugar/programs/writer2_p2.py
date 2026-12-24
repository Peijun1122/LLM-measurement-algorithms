# Idea: heights of four peaks over a straight local baseline, with a 4x4 matrix for the overlap
import numpy as np

# peak centre, left foot, right foot
PEAKS = [(835, 800, 890), (627, 570, 680), (1125, 1095, 1185), (518, 485, 535)]


def level(s, w, c, h=4):
    return np.median(s[np.abs(w - c) < h])


def heights(s, w):
    out = []
    for c, a, b in PEAKS:
        ya, yb = level(s, w, a), level(s, w, b)
        out.append(level(s, w, c) - (ya + (yb - ya) * (c - a) / (b - a)))
    return np.array(out)


def estimate(y, w, P, W):
    h0 = heights(W, w)
    A = np.array([heights(p, w) - h0 for p in P]).T
    f = np.linalg.lstsq(A, heights(y, w) - h0, rcond=None)[0]
    return np.clip(f, 0, 1)
