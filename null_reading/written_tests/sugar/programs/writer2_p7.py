# Idea: normalise every spectrum (zero mean, unit spread) and fit the mixture that looks most alike
import numpy as np
from scipy.optimize import nnls


def snv(s):
    return (s - s.mean()) / s.std()


def estimate(y, w, P, W):
    m = (w > 340) & (w < 1500)
    A = np.array([snv(s[m]) for s in (*P, W)]).T
    c, _ = nnls(A, snv(y[m]))
    return np.clip(c[:4] / max(c.sum(), 1e-9), 0, 1)
