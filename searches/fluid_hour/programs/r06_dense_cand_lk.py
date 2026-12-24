import numpy as np
from scipy import ndimage as nd
# idea: dense per-pixel field instead of one affine fit. Background G removed + top-hat. Candidate displacements from a narrow (centre)
# and a wide correlation; for every candidate a dense translational Lucas-Kanade (Gaussian window sigma 4) refines a per-pixel field;
# every pixel then softly picks the candidate with the lowest local matching cost; the answer is the mean of the field over the centre.
# Shear layers through the centre are thus split pixel by pixel, not forced into one affine compromise.

N = 128; C0 = 36; M = 56                       # computing region 36:92
_YY, _XX = np.mgrid[:N, :N].astype(float)
_Y, _X = _YY[C0:C0 + M, C0:C0 + M], _XX[C0:C0 + M, C0:C0 + M]
_WC = np.exp(-((_XX - 63.5) ** 2 + (_YY - 63.5) ** 2) / (2 * 22.0 ** 2))
_WN = np.exp(-((_XX - 63.5) ** 2 + (_YY - 63.5) ** 2) / (2 * 8.0 ** 2))
_WF = np.exp(-((_X - 63.5) ** 2 + (_Y - 63.5) ** 2) / (2 * 4.0 ** 2))
SL = 4.0; SE = 4.0; TEMP = 0.05; ITS = 6


def _p3(l, m, r):
    d = l - 2 * m + r
    return 0.0 if d >= 0 else float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _cands(a, b, WC, R=12, k=3):
    A = (a - (a * WC).sum() / WC.sum()) * WC
    Bm = b - b.mean()
    c = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(A)) * np.fft.fft2(Bm)).real)
    S = c[64 - R:64 + R + 1, 64 - R:64 + R + 1]
    pk = (S == nd.maximum_filter(S, size=3)) & (S > 0.3 * S.max())
    pk[[0, -1], :] = False; pk[:, [0, -1]] = False
    ii, jj = np.nonzero(pk); o = np.argsort(-S[ii, jj])[:k]
    out = [(j - R + _p3(S[i, j - 1], S[i, j], S[i, j + 1]), i - R + _p3(S[i - 1, j], S[i, j], S[i + 1, j])) for i, j in zip(ii[o], jj[o])]
    if not out:
        i, j = np.unravel_index(np.argmax(S), S.shape); out = [(float(j - R), float(i - R))]
    return out


def _pre(X):
    return X - nd.grey_opening(nd.gaussian_filter(X, 0.7), size=5)


def _dense(a, b, ay, ax, c):
    U = np.full((M, M), c[0]); V = np.full((M, M), c[1])
    aa = a[C0:C0 + M, C0:C0 + M]; axx = ax[C0:C0 + M, C0:C0 + M]; ayy = ay[C0:C0 + M, C0:C0 + M]
    g = lambda q: nd.gaussian_filter(q, SL, mode='nearest')
    for it in range(ITS):
        bw = nd.map_coordinates(b, [_Y + V, _X + U], order=3, mode='nearest')
        by, bx = np.gradient(bw)
        gx = 0.5 * (axx + bx); gy = 0.5 * (ayy + by); r = bw - aa
        Sxx, Sxy, Syy, Sxr, Syr = g(gx * gx), g(gx * gy), g(gy * gy), g(gx * r), g(gy * r)
        lam = 1e-2 * (Sxx + Syy).mean() + 1e-9
        Sxx = Sxx + lam; Syy = Syy + lam
        det = Sxx * Syy - Sxy * Sxy
        du = -(Syy * Sxr - Sxy * Syr) / det; dv = -(Sxx * Syr - Sxy * Sxr) / det
        U = U + np.clip(du, -1, 1); V = V + np.clip(dv, -1, 1)
    bw = nd.map_coordinates(b, [_Y + V, _X + U], order=3, mode='nearest')
    E = nd.gaussian_filter((bw - aa) ** 2, SE, mode='nearest') / (nd.gaussian_filter(aa * aa + bw * bw, SE, mode='nearest') + 1e-6)
    return U, V, E


def estimate(A, B, G):
    a = _pre(np.asarray(A, float) - G); b = _pre(np.asarray(B, float) - G)
    C = _cands(a, b, _WN) + _cands(a, b, _WC)
    D = []
    for c in C:
        if all(np.hypot(c[0] - e[0], c[1] - e[1]) > 1.0 for e in D):
            D.append(c)
    ay, ax = np.gradient(a)
    F = [_dense(a, b, ay, ax, c) for c in D]
    E = np.array([f[2] for f in F])
    P = np.exp(-(E - E.min(0)) / TEMP); P /= P.sum(0)
    U = sum(P[k] * F[k][0] for k in range(len(F))); V = sum(P[k] * F[k][1] for k in range(len(F)))
    w = _WF
    return float((w * U).sum() / w.sum()), float((w * V).sum() / w.sum())
