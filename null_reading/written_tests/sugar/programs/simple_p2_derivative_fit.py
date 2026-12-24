# least squares on the smoothed first derivative, which removes a slowly varying background
import numpy as np
from scipy.signal import savgol_filter
def estimate(y, w, P, W):
    k = (w > 350) & (w < 1500); d = lambda S: savgol_filter(S, 15, 2, 1, axis=-1)[..., k]; A = np.c_[d(P - W).T, d(W)]; return np.linalg.lstsq(A, d(y), rcond=None)[0][:4]
