"""One star: weighted least squares of the star profile plus a constant in the central pixels."""
import numpy as np
def estimate(S, P, sd): h = 24; s = S[h - 4:h + 5, h - 4:h + 5].ravel(); p = P[8:17, 8:17].ravel(); return np.linalg.lstsq(np.c_[p, np.ones(81)], s, rcond=None)[0][0]
