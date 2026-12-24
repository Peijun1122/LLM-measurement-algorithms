import numpy as np
from scipy.ndimage import map_coordinates, median_filter
# the recipe of professional software: background removed, multi-pass window deformation (64, 32, 16, 12, 12 pixels) on a grid of nodes, Gaussian sub-pixel peak, median validation between neighbours, mean of the field at the centre
Y, X = np.mgrid[0:128, 0:128].astype(float); C = 63.5
PASS = ((64, 5, 14., 24), (32, 9, 9., 12), (16, 11, 6., 6), (12, 11, 4., 4), (12, 11, 4., 4))     # window, nodes per side, spacing, largest correction
def _peak(I, J, w, m):                                       # I, J: (k, w, w) windows -> displacement of the correlation peak, at most m
    I, J = I - I.mean((1, 2), keepdims=True), J - J.mean((1, 2), keepdims=True); c = np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(I)) * np.fft.rfft2(J), s=(w, w)), axes=(1, 2)); h = w // 2; m = min(m, h - 2); s = c[:, h - m:h + m + 1, h - m:h + m + 1]; k = s.reshape(len(s), -1).argmax(1); j, i = k // (2 * m + 1) + h - m, k % (2 * m + 1) + h - m; n = np.arange(len(s)); z = np.maximum(c, 1e-3 * c.max((1, 2), keepdims=True) + 1e-9); L = lambda a, b: np.log(z[n, a, b]); f = lambda a, b, d: np.clip(np.where(np.abs(a - 2 * b + d) > 1e-9, .5 * (a - d) / np.where(np.abs(a - 2 * b + d) > 1e-9, a - 2 * b + d, 1), 0), -.6, .6)
    return i - h + f(L(j, i - 1), L(j, i), L(j, i + 1)), j - h + f(L(j - 1, i), L(j, i), L(j + 1, i))
def _dense(U, n, d): g = lambda q: np.clip((q - C) / d + (n - 1) / 2, 0, n - 1); return map_coordinates(U, [g(Y), g(X)], order=1, mode="nearest")
def _clean(U, V):                                            # normalised median test, outliers replaced by the median of the neighbours
    r = []; foot = np.ones((3, 3)); foot[1, 1] = 0
    for Q in (U, V): m = median_filter(Q, footprint=foot, mode="nearest"); r.append((m, np.abs(Q - m) / (median_filter(np.abs(Q - m), footprint=foot, mode="nearest") + .1)))
    bad = np.hypot(r[0][1], r[1][1]) > 3; return np.where(bad, r[0][0], U), np.where(bad, r[1][0], V)
def estimate(A, B, G):
    A, B = np.clip(A - G, 0, None), np.clip(B - G, 0, None); fu = fv = np.zeros((128, 128))
    for w, n, d, m in PASS:
        a, b = (map_coordinates(I, [Y + s * fv / 2, X + s * fu / 2], order=3, mode="nearest") if fu.any() or fv.any() else I for I, s in ((A, -1), (B, 1))); p = C + (np.arange(n) - (n - 1) / 2) * d; lo = np.round(p - w / 2 + .5).astype(int); lo = np.clip(lo, 0, 128 - w); jj, ii = np.meshgrid(lo, lo, indexing="ij"); o = np.arange(w); P = np.stack([a[j:j + w, i:i + w] for j, i in zip(jj.ravel(), ii.ravel())]); Q = np.stack([b[j:j + w, i:i + w] for j, i in zip(jj.ravel(), ii.ravel())]); du, dv = _peak(P, Q, w, m)
        ci, cj = (lo + w / 2 - .5).round().astype(int), None; U = fu[np.ix_(ci, ci)] + du.reshape(n, n); V = fv[np.ix_(ci, ci)] + dv.reshape(n, n); U, V = _clean(U, V); fu, fv = _dense(U, n, d), _dense(V, n, d)
    return fu[59:69, 59:69].mean(), fv[59:69, 59:69].mean()
