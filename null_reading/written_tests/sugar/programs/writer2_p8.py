# Idea: second derivative removes the smooth background, then ordinary least squares in the fingerprint region
import numpy as np
from scipy.signal import savgol_filter


def estimate(y, w, P, W):
    m = (w > 400) & (w < 1500)
    d = lambda s: savgol_filter(s, 21, 3, deriv=2, axis=-1)[..., m]
    f = np.linalg.lstsq(d(P - W).T, d(y - W), rcond=None)[0]
    return np.clip(f, 0, 1)
