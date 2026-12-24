# Idea: ratios of sugar peaks to the water band at 1640 as internal standard, linear in the fractions
import numpy as np
from scipy.optimize import nnls

PEAKS = [370, 422, 461, 518, 546, 627, 835, 868, 917, 1065, 1125, 1265, 1370, 1460]


def ratios(s, w):
    dark = np.median(s[w < 260])  # detector offset
    water = np.mean(np.sort(s[(w > 1610) & (w < 1665)])[2:-2]) - dark
    return np.array([np.median(s[np.abs(w - c) < 5]) - dark for c in PEAKS]) / water


def estimate(y, w, P, W):
    r0 = ratios(W, w)
    A = np.array([ratios(p, w) - r0 for p in P]).T
    f, _ = nnls(A, ratios(y, w) - r0)
    return np.clip(f, 0, 1)
