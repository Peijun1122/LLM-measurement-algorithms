# Idea: one characteristic peak per sugar, height above water divided by the same height in the pure stock
import numpy as np

PEAKS = [835.0, 627.0, 1125.0, 518.0]  # sucrose, fructose, maltose, glucose


def estimate(y, w, P, W):
    out = np.zeros(4)
    for k, c in enumerate(PEAKS):
        m = np.abs(w - c) < 5
        water = np.median(W[m])
        out[k] = (np.median(y[m]) - water) / (np.median(P[k][m]) - water)
    return np.clip(out, 0, 1)
