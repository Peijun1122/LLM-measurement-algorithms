import numpy as np
from scipy import ndimage as nd
# idea: r04 + candidates from union of wide (sigma 22) and narrow (sigma 6) correlations, deduped; r03 + mixing weighted by particle energy (texture), harder labels, 3 candidates. layered motion. Background G removed. Candidate displacements = peaks of a wide (Gaussian sigma 20) correlation over the 128 window.
# Each pixel gets a soft label from a locally smoothed matching cost per candidate; each layer is refined by robust affine Lucas-Kanade
# with weights = centre Gaussian x layer probability; answer = layer displacements mixed by their share of the central region.
# A known push moves every layer the same way, so the answer is equivariant by construction (no displacement-dependent mode choice).

N = 64; O = 32
_Y, _X = np.mgrid[:N, :N].astype(float)
_x = (_X - 31.5) / 10; _y = (_Y - 31.5) / 10
_R2 = (_X - 31.5) ** 2 + (_Y - 31.5) ** 2
_YY, _XX = np.mgrid[:128, :128].astype(float)
_WC = np.exp(-((_XX - 63.5) ** 2 + (_YY - 63.5) ** 2) / (2 * 22.0 ** 2))
_K = np.fft.fftfreq(128)
_WN = np.exp(-((_XX - 63.5) ** 2 + (_YY - 63.5) ** 2) / (2 * 7.0 ** 2))


def _p3(l, m, r):
    d = l - 2 * m + r
    return 0.0 if d >= 0 else float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _cands(a, b, R=12, k=3, WC=_WC):
    A = (a - (a * WC).sum() / WC.sum()) * WC
    Bm = b - b.mean()
    c = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(A)) * np.fft.fft2(Bm)).real)
    S = c[64 - R:64 + R + 1, 64 - R:64 + R + 1]
    pk = (S == nd.maximum_filter(S, size=3)) & (S > 0.25 * S.max())
    pk[[0, -1], :] = False; pk[:, [0, -1]] = False
    ii, jj = np.nonzero(pk); o = np.argsort(-S[ii, jj])[:k]
    out = [(j - R + _p3(S[i, j - 1], S[i, j], S[i, j + 1]), i - R + _p3(S[i - 1, j], S[i, j], S[i + 1, j])) for i, j in zip(ii[o], jj[o])]
    if not out:
        i, j = np.unravel_index(np.argmax(S), S.shape); out = [(float(j - R), float(i - R))]
    return out


def _shift(b, d):
    return np.fft.ifft2(np.fft.fft2(b) * np.exp(2j * np.pi * (_K[None] * d[0] + _K[:, None] * d[1]))).real


def _lk(A, B, p, wm, st=((1.0, 5), (0.0, 6))):
    for sg, its in st:
        a = nd.gaussian_filter(A, sg) if sg else A
        b = nd.gaussian_filter(B, sg) if sg else B
        ay, ax = np.gradient(a)
        for _ in range(its):
            U = p[0] + p[1] * _x + p[2] * _y; V = p[3] + p[4] * _x + p[5] * _y
            yy, xx = _Y + O + V, _X + O + U
            bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
            by, bx = np.gradient(bw)
            aa = a[O:O + N, O:O + N]
            axx, ayy = ax[O:O + N, O:O + N], ay[O:O + N, O:O + N]
            gx = 0.5 * (axx + bx); gy = 0.5 * (ayy + by)
            r = bw - aa
            sc = np.sqrt((wm * r * r).sum() / (wm.sum() + 1e-12)) + 1e-9
            w = (wm / (1 + (r / (2 * sc)) ** 2)).ravel()
            J = np.stack([gx, gx * _x, gx * _y, gy, gy * _x, gy * _y], -1).reshape(-1, 6)
            H = J.T @ (J * w[:, None])
            H += np.eye(6) * (1e-4 * np.trace(H) + 1e-12)
            dp = -np.linalg.solve(H, J.T @ (w * r.ravel()))
            dp[[0, 3]] = np.clip(dp[[0, 3]], -1, 1)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -.5, .5)
            p = p + dp
            if abs(dp[0]) + abs(dp[3]) < 1e-3:
                break
    return p


SC = 3.0      # smoothing of the per-pixel cost
TEMP = 0.08
SW = 6.0      # centre weight for refinement
SM = 5.0      # centre weight for the mixing


def _labels(a, b, C):
    E = []
    for d in C:
        bw = _shift(b, d)
        E.append(nd.gaussian_filter((bw - a) ** 2, SC) / (nd.gaussian_filter(a * a + bw * bw, SC) + 1e-6))
    E = np.array(E)
    L = np.exp(-(E - E.min(0)) / TEMP)
    return L / L.sum(0)


def estimate(A, B, G):
    a = np.asarray(A, float) - G; b = np.asarray(B, float) - G
    a = a - nd.gaussian_filter(a, 8); b = b - nd.gaussian_filter(b, 8)
    C = _cands(a, b, k=2, WC=_WN) + _cands(a, b, k=3)
    D = []
    for c in C:
        if all(np.hypot(c[0] - e[0], c[1] - e[1]) > 1.0 for e in D):
            D.append(c)
    C = D
    P = _labels(a, b, C)
    w0 = np.exp(-_R2 / (2 * SW ** 2)); wmix = np.exp(-_R2 / (2 * SM ** 2))
    wt = wmix * nd.gaussian_filter(a * a, 2)[O:O + N, O:O + N]; res = []; mass = []
    for k, d in enumerate(C):
        pk = P[k, O:O + N, O:O + N]
        m = (wt * pk).sum() / wt.sum()
        if m < 0.03:
            continue
        p = _lk(a, b, np.array([d[0], 0, 0, d[1], 0, 0], float), w0 * pk)
        res.append((p[0], p[3])); mass.append(m)
    if not res:
        p = _lk(a, b, np.array([C[0][0], 0, 0, C[0][1], 0, 0], float), w0)
        return float(p[0]), float(p[3])
    res = np.array(res); mass = np.array(mass) / np.sum(mass)
    u, v = mass @ res
    return float(u), float(v)
