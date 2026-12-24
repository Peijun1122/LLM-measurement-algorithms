"""Whitened profile filter (GLS amplitude of profile + constant in the central 9x9; covariance = white noise + c * profile autocorrelation) whose clutter weight c is chosen per stamp from the stamp's own crowding: t = robust spread of a matched-filter map of the residual (stamp minus the central star found by a reference filter, so adding a star at the centre does not change t) relative to its pure-noise value; c = 1.22 * t**1.5."""
import numpy as np
from scipy.signal import correlate2d
from scipy.ndimage import correlate
H = 4; CG = np.exp(np.linspace(np.log(0.3), np.log(1000), 25)); JREF = 12; JSTAT = 6; CA = 1.22; CB = 1.5
Y, X = np.mgrid[0:48, 0:48]; R = np.hypot(X - 24, Y - 24); RING = (R > 4) & (np.abs(X - 24) <= 19) & (np.abs(Y - 24) <= 19)
_W = {}
def _prep(P):
    k = P.tobytes()
    if k not in _W:
        if len(_W) > 8: _W.clear()
        n = 2 * H + 1; A = correlate2d(P, P, mode="full"); c = A.shape[0] // 2
        Yy, Xx = np.mgrid[-H:H + 1, -H:H + 1]; dy = Yy.ravel()[:, None] - Yy.ravel()[None]; dx = Xx.ravel()[:, None] - Xx.ravel()[None]
        K = A[c + dy, c + dx] / A[c, c]; B = np.c_[P[12 - H:13 + H, 12 - H:13 + H].ravel(), np.ones(n * n)]
        Ws = []
        for cl in CG:
            Ci = np.linalg.inv(np.eye(n * n) + cl * K); Ws.append((Ci @ B @ np.linalg.inv(B.T @ Ci @ B))[:, 0])
        PP = np.zeros((48, 48)); PP[12:37, 12:37] = P
        _W[k] = (np.array(Ws), PP)
    return _W[k]
def estimate(S, P, sd):
    Ws, PP = _prep(P); S = np.asarray(S, float); box = S[24 - H:25 + H, 24 - H:25 + H].ravel()
    Rs = S - (box @ Ws[JREF]) * PP
    w = Ws[JSTAT].reshape(2 * H + 1, 2 * H + 1); o = correlate(Rs, w, mode="nearest")[RING]
    t = 1.4826 * np.median(np.abs(o - np.median(o))) / (sd * np.sqrt((w ** 2).sum()))
    c = np.clip(CA * t ** CB, CG[0], CG[-1]); j = int(np.round((np.log(c) - np.log(CG[0])) / (np.log(CG[1]) - np.log(CG[0]))))
    return float(box @ Ws[j])
