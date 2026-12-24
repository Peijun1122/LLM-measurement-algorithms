# Idea: areas of broad bands above the water spectrum, solved as a small linear system
import numpy as np
from scipy.optimize import nnls
from scipy.signal import medfilt

BANDS = [(340, 400), (400, 480), (480, 570), (570, 670), (800, 890),
         (890, 950), (1000, 1100), (1100, 1170), (1230, 1290), (1300, 1430)]


def areas(s, w):
    return np.array([np.mean(s[(w >= a) & (w < b)]) for a, b in BANDS])


def estimate(y, w, P, W):
    a0 = areas(W, w)
    A = np.array([areas(p, w) - a0 for p in P]).T
    f, _ = nnls(A, areas(medfilt(y, 5), w) - a0)
    return np.clip(f, 0, 1)
