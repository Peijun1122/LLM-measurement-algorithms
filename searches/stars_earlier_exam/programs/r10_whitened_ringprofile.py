"""Whitened profile filter in the central 9x9 box: generalized least squares amplitude of the star profile plus a constant, with pixel covariance = white noise + CLUT * (profile autocorrelation) for the clutter of unresolved stars. The template is the profile averaged over a ring of radius LAP px (expected profile for a star whose position is known to a few tenths of a pixel; LAP=0 is the plain profile)."""
import numpy as np
from scipy.signal import correlate2d
from scipy.ndimage import shift as _shift
H = 4; CLUT = 10.0; LAP = 0.25
_W = {}
def _weights(P):
    n = 2 * H + 1; A = correlate2d(P, P, mode="full"); c = A.shape[0] // 2
    Y, X = np.mgrid[-H:H + 1, -H:H + 1]; dy = Y.ravel()[:, None] - Y.ravel()[None]; dx = X.ravel()[:, None] - X.ravel()[None]
    Ci = np.linalg.inv(np.eye(n * n) + CLUT * A[c + dy, c + dx] / A[c, c])
    Q = np.zeros((48, 48)); Q[12:37, 12:37] = P
    if LAP > 0:
        Q = sum(_shift(Q, (LAP * np.sin(t), LAP * np.cos(t)), order=3) for t in np.linspace(0, 2 * np.pi, 12, endpoint=False)) / 12
    B = np.c_[Q[24 - H:25 + H, 24 - H:25 + H].ravel(), np.ones(n * n)]
    return (Ci @ B @ np.linalg.inv(B.T @ Ci @ B))[:, 0]
def estimate(S, P, sd):
    k = P.tobytes()
    if k not in _W:
        if len(_W) > 8: _W.clear()
        _W[k] = _weights(P)
    return float(np.asarray(S, float)[24 - H:25 + H, 24 - H:25 + H].ravel() @ _W[k])
