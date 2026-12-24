"""Point-symmetry deblending followed by a clutter-aware profile filter.
1. Symmetric part of the stamp about its centre: mean of the stamp and its 180-degree rotation minus the absolute
   (slightly smoothed, sigma 0.8 px) half-difference = a smoothed pixel-wise min(stamp, rotated stamp). Light without a
   mirror partner (neighbours) is removed; smoothing the difference keeps pixel noise from being clipped.
2. Amplitude of the equally treated profile plus a constant in the central 9x9 box, generalised least squares with
   covariance = white noise + one unit of clutter of unresolved stars (profile autocorrelation)."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import correlate2d
SIG = 0.8; C = 1.0; H = 4
_c = {}
def _sym(I):
    J = I[::-1, ::-1]; d = gaussian_filter(0.5 * (I - J), SIG)
    return 0.5 * (I + J) - np.abs(d)
def _prep(P):
    k = P.tobytes()
    if k not in _c:
        if len(_c) > 8: _c.clear()
        n = 2 * H + 1; A = correlate2d(P, P, mode='full'); c = A.shape[0] // 2
        Y, X = np.mgrid[-H:H + 1, -H:H + 1]; K = A[c + Y.ravel()[:, None] - Y.ravel()[None], c + X.ravel()[:, None] - X.ravel()[None]] / A[c, c]
        PP = np.zeros((49, 49)); PP[12:37, 12:37] = P; t = _sym(PP)[24 - H:25 + H, 24 - H:25 + H].ravel()
        Ci = np.linalg.inv(np.eye(n * n) + C * K); B = np.c_[t, np.ones(n * n)]
        _c[k] = (Ci @ B @ np.linalg.inv(B.T @ Ci @ B))[:, 0]
    return _c[k]
def estimate(S, P, sd):
    w = _prep(P); I = np.pad(np.asarray(S, float), ((0, 1), (0, 1)), mode='edge')
    return float(_sym(I)[24 - H:25 + H, 24 - H:25 + H].ravel() @ w)
