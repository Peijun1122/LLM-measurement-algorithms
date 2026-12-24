"""The recipe of professional crowded-field photometry: list of local maxima, sky from the clipped mode of the stamp, stars closer than 8 pixels to each other form a group, positions and brightnesses of the whole group fitted together to the 5x5 pixels around every member."""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, spline_filter, map_coordinates
Y, X = np.mgrid[0:48, 0:48].astype(float)
def _sky(S):
    s = S.ravel()
    for _ in range(8): m, d = np.median(s), s.std(); t = s[np.abs(s - m) < 2.5 * d]; s = t if len(t) > 200 else s
    return 3 * np.median(s) - 2 * s.mean()
def estimate(S, P, sd):
    J = S - _sky(S); G = gaussian_filter(J, 1.); m = (G == maximum_filter(G, 5)) & (G > 2.2 * sd) & (X > 2) & (X < 45) & (Y > 2) & (Y < 45); j, i = np.nonzero(m); L = [(24., 24.)] + [(float(a), float(b)) for a, b in zip(i, j) if np.hypot(a - 24, b - 24) > 1.8]; L = np.array(L); g = {0}
    while True:
        n = {k for k in range(len(L)) if k not in g and min(np.hypot(*(L[k] - L[q])) for q in g) < 8 and np.hypot(*(L[k] - 24)) < 18}
        if not n: break
        g |= n
    x, y = L[sorted(g)].T; C = spline_filter(np.pad(P, 4)); pr = lambda a, b: map_coordinates(C, [PY - b + 16, PX - a + 16], order=3, prefilter=False, mode="constant"); w = np.zeros((48, 48), bool)
    for a, b in zip(x, y): w |= (np.abs(X - round(a)) <= 2) & (np.abs(Y - round(b)) <= 2)
    PX, PY = X[w], Y[w]; d = J[w]; x0, y0 = x.copy(), y.copy()
    for it in range(8):
        M = np.stack([pr(a, b) for a, b in zip(x, y)], 1); f = np.linalg.lstsq(M, d, rcond=None)[0]; D = np.concatenate([np.stack([(pr(a + .05, b) - pr(a - .05, b)) * 10 * q for a, b, q in zip(x, y, f)], 1), np.stack([(pr(a, b + .05) - pr(a, b - .05)) * 10 * q for a, b, q in zip(x, y, f)], 1)], 1); A = np.c_[M, D]; R = np.diag(np.r_[np.zeros(len(x)), np.full(2 * len(x), sd * .5)]); s = np.linalg.lstsq(np.r_[A, R], np.r_[d - M @ f, np.zeros(3 * len(x))], rcond=None)[0][len(x):]; s = np.clip(s, -.5, .5); x = np.clip(x + s[:len(x)], x0 - 1.5, x0 + 1.5); y = np.clip(y + s[len(x):], y0 - 1.5, y0 + 1.5)
    return float(np.linalg.lstsq(np.stack([pr(a, b) for a, b in zip(x, y)], 1), d, rcond=None)[0][0])
