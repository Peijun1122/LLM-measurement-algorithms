# non-negative mixture of the four solutions and water over the whole spectrum, with a constant background
import numpy as np
from scipy.optimize import nnls
def estimate(y, w, P, W):
    A = np.c_[P.T, W, np.ones(len(w)) * W.mean()]; s = 1 / np.sqrt(np.maximum(W, 1)); c = nnls(A * s[:, None], y * s)[0]; return c[:4] / max(c[:5].sum(), 1e-9)
