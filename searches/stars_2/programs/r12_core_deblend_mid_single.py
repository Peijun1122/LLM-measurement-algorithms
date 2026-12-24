"""Ablation of r09: its deblend gate, but no median with s4/h4 (deblend or symmetric filter only).
Core deblend on top of r02. A single profile (position free, plane background) and a pair of profiles are fitted to
the pixels within 4 px of the centre, with noise + 5% model error weights. If the pair lowers the weighted residual by
more than 40% and its members are 1.5-3.5 px apart (closer pairs cannot be told from the shape
differences of real stars), the stamp is a blend whose peak was pulled by an unresolved companion:
the brighter member's amplitude is returned. Otherwise the point-symmetric deblending + clutter filter of r02."""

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
def _sym_estimate(S, P, sd):
    w = _prep(P); I = np.pad(np.asarray(S, float), ((0, 1), (0, 1)), mode='edge')
    return float(_sym(I)[24 - H:25 + H, 24 - H:25 + H].ravel() @ w)

import numpy as np
from scipy.ndimage import spline_filter, map_coordinates
from scipy.optimize import least_squares
RF = 4.0; GAIN = 0.4; SEPMIN = 1.5; SEPMAX = 3.5; ALPHA = 0.05; BASE = 'r02'; PLANE = 1; RET = 'bright'; CONS = 0; FMIN = 0.0; PULLMIN = 0.0
Yg, Xg = np.mgrid[0:48, 0:48].astype(float); M = np.hypot(Xg - 24, Yg - 24) <= RF; X = Xg[M] - 24; Y = Yg[M] - 24
_cf = {}
def psf(Cf, x, y): return map_coordinates(Cf, [Y - y + 16, X - x + 16], order=3, prefilter=False, mode='constant')
def estimate(S, P, sd):
    e0 = _sym_estimate(S, P, sd)
    k = P.tobytes()
    if k not in _cf: _cf[k] = spline_filter(np.pad(P, 4), order=3)
    Cf = _cf[k]; d = np.asarray(S, float)[M]
    nb = 3 if PLANE else 1
    def bgc(t): return t[0] + (t[1] * X + t[2] * Y if PLANE else 0)
    def m1(t): return t[nb] * psf(Cf, t[nb + 1], t[nb + 2]) + bgc(t)
    t1 = least_squares(lambda t: m1(t) - d, np.r_[np.median(d), np.zeros(nb - 1), max(e0, d.max() * 20), 0, 0], bounds=(np.r_[-np.inf * np.ones(nb), 0, -1.5, -1.5], np.r_[np.inf * np.ones(nb), np.inf, 1.5, 1.5])).x
    r = d - m1(t1); w = np.sqrt(sd ** 2 + (ALPHA * np.abs(m1(t1) - bgc(t1))) ** 2)
    chi1 = ((r / w) ** 2).sum()
    j = np.argmax(r); x2, y2 = X[j], Y[j]
    if np.hypot(x2 - t1[nb + 1], y2 - t1[nb + 2]) < SEPMIN: return (e0, None) if RET == 'comp' else e0
    def m2(t): return t[nb] * psf(Cf, t[nb + 1], t[nb + 2]) + t[nb + 3] * psf(Cf, t[nb + 4], t[nb + 5]) + bgc(t)
    t0 = np.r_[t1[:nb], t1[nb] * 0.8, t1[nb + 1], t1[nb + 2], t1[nb] * 0.3, x2, y2]
    lo = np.r_[-np.inf * np.ones(nb), 0, -2, -2, 0, -4, -4]; hi = np.r_[np.inf * np.ones(nb), np.inf, 2, 2, np.inf, 4, 4]
    t2 = least_squares(lambda t: (m2(t) - d) / w, np.clip(t0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi)).x
    chi2 = (((d - m2(t2)) / w) ** 2).sum()
    sep = np.hypot(t2[nb + 1] - t2[nb + 4], t2[nb + 2] - t2[nb + 5])
    if chi2 < (1 - GAIN) * chi1 and SEPMIN <= sep <= SEPMAX:
        fa, fb = t2[nb], t2[nb + 3]
        da = np.hypot(t2[nb + 1], t2[nb + 2]); db = np.hypot(t2[nb + 4], t2[nb + 5])
        if fb > fa: fa, fb, da, db = fb, fa, db, da; ia, ib = nb + 3, nb
        else: ia, ib = nb, nb + 3
        if da < PULLMIN: return (e0, None) if RET == 'comp' else e0
        if CONS and da > db: return (e0, None) if RET == 'comp' else e0
        if fb < FMIN * fa: return (e0, None) if RET == 'comp' else e0
        if RET == 'sub':
            Yf, Xf = np.mgrid[0:48, 0:48].astype(float)
            comp = fb * map_coordinates(Cf, [Yf - 24 - t2[ib + 2] + 16, Xf - 24 - t2[ib + 1] + 16], order=3, prefilter=False, mode='constant')
            return float(_sym_estimate(np.asarray(S, float) - comp, P, sd))
        if RET == 'bright': return float(fa)
        if RET == 'min': return float(min(fa, e0))
        if RET == 'comp':
            Yf, Xf = np.mgrid[0:48, 0:48].astype(float)
            return fa, fb * map_coordinates(Cf, [Yf - 24 - t2[ib + 2] + 16, Xf - 24 - t2[ib + 1] + 16], order=3, prefilter=False, mode='constant')
        da = np.hypot(t2[nb + 1], t2[nb + 2]); db = np.hypot(t2[nb + 4], t2[nb + 5]); return float(fa if da < db else fb)
    return (e0, None) if RET == 'comp' else e0
