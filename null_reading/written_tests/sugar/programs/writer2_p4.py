# Idea: non-negative least squares of the whole spectrum on the four stocks, water and a constant
import numpy as np
from scipy.optimize import nnls


def estimate(y, w, P, W):
    one = np.full(len(w), np.mean(W))
    A = np.column_stack([P.T, W, one, -one])
    c, _ = nnls(A, y)
    total = c[:5].sum()  # overall brightness: stocks and water fill the well
    return np.clip(c[:4] / max(total, 1e-9), 0, 1)
