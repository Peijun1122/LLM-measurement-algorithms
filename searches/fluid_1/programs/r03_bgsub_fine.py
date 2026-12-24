import numpy as np
from scipy import ndimage as nd
from scipy.ndimage import map_coordinates, median_filter
# idea: wide context only chooses the basin, the centre data decide the value.
# 1. guide: background removed, four passes of window deformation on the 128 window (64, 32, 16, 12 px windows,
#    median validation) -> predicted displacement and gradient at the centre.
# 2. fine: robust affine Lucas-Kanade (as s2: top-hat images, Cauchy weights, Gaussian support) on the central 48x48,
#    started from the guide and from the strongest local correlation peaks; candidates scored by matching cost plus a
#    penalty for disagreeing with the guide. Fine images are background-subtracted (A - G, not clipped) before the top-hat:
#    static background is a zero-motion attractor.
MODE = "guide+peaks"; LAM = 1.0
YY, XX = np.mgrid[0:128, 0:128].astype(float); C = 63.5
GPASS = ((64, 5, 14., 24), (32, 9, 9., 12), (16, 11, 6., 6), (12, 11, 4., 4))
def _peak(I, J, w, m):
    I, J = I - I.mean((1, 2), keepdims=True), J - J.mean((1, 2), keepdims=True); c = np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(I)) * np.fft.rfft2(J), s=(w, w)), axes=(1, 2)); h = w // 2; m = min(m, h - 2); s = c[:, h - m:h + m + 1, h - m:h + m + 1]; k = s.reshape(len(s), -1).argmax(1); j, i = k // (2 * m + 1) + h - m, k % (2 * m + 1) + h - m; n = np.arange(len(s)); z = np.maximum(c, 1e-3 * c.max((1, 2), keepdims=True) + 1e-9); L = lambda a, b: np.log(z[n, a, b]); f = lambda a, b, d: np.clip(np.where(np.abs(a - 2 * b + d) > 1e-9, .5 * (a - d) / np.where(np.abs(a - 2 * b + d) > 1e-9, a - 2 * b + d, 1), 0), -.6, .6)
    return i - h + f(L(j, i - 1), L(j, i), L(j, i + 1)), j - h + f(L(j - 1, i), L(j, i), L(j + 1, i))
def _dense(U, n, d): g = lambda q: np.clip((q - C) / d + (n - 1) / 2, 0, n - 1); return map_coordinates(U, [g(YY), g(XX)], order=1, mode="nearest")
def _clean(U, V):
    r = []; foot = np.ones((3, 3)); foot[1, 1] = 0
    for Q in (U, V): m = median_filter(Q, footprint=foot, mode="nearest"); r.append((m, np.abs(Q - m) / (median_filter(np.abs(Q - m), footprint=foot, mode="nearest") + .1)))
    bad = np.hypot(r[0][1], r[1][1]) > 3; return np.where(bad, r[0][0], U), np.where(bad, r[1][0], V)
def _guide(A, B):
    fu = fv = np.zeros((128, 128))
    for w, n, d, m in GPASS:
        a, b = (map_coordinates(I, [YY + s * fv / 2, XX + s * fu / 2], order=1, mode="nearest") if fu.any() or fv.any() else I for I, s in ((A, -1), (B, 1)))
        p = C + (np.arange(n) - (n - 1) / 2) * d; lo = np.clip(np.round(p - w / 2 + .5).astype(int), 0, 128 - w); jj, ii = np.meshgrid(lo, lo, indexing="ij")
        P = np.stack([a[j:j + w, i:i + w] for j, i in zip(jj.ravel(), ii.ravel())]); Q = np.stack([b[j:j + w, i:i + w] for j, i in zip(jj.ravel(), ii.ravel())]); du, dv = _peak(P, Q, w, m)
        ci = (lo + w / 2 - .5).round().astype(int); U = fu[np.ix_(ci, ci)] + du.reshape(n, n); V = fv[np.ix_(ci, ci)] + dv.reshape(n, n); U, V = _clean(U, V); fu, fv = _dense(U, n, d), _dense(V, n, d)
    c = slice(54, 74); gy, gx = np.gradient(fu[c, c]); hy, hx = np.gradient(fv[c, c])
    return np.array([fu[c, c].mean(), gx.mean() * 10, gy.mean() * 10, fv[c, c].mean(), hx.mean() * 10, hy.mean() * 10])

N = 48
_Y, _X = np.mgrid[:N, :N].astype(float); _x = (_X - 23.5) / 10; _y = (_Y - 23.5) / 10; _R2 = (_X - 23.5) ** 2 + (_Y - 23.5) ** 2
def _p3(l, m, r):
    d = l - 2 * m + r
    return 0.0 if d >= 0 else float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
def _cands(A, B, s=8.0, R=8, k=3):
    w = np.exp(-_R2 / (2 * s * s)); a = (A - A.mean()) * w; b = B - B.mean()
    c = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real); S = c[N // 2 - R:N // 2 + R + 1, N // 2 - R:N // 2 + R + 1]
    pk = (S == nd.maximum_filter(S, size=3)) & (S > 0.5 * S.max()); pk[[0, -1], :] = False; pk[:, [0, -1]] = False
    ii, jj = np.nonzero(pk); o = np.argsort(-S[ii, jj])[:k]
    out = [(j - R + _p3(S[i, j - 1], S[i, j], S[i, j + 1]), i - R + _p3(S[i - 1, j], S[i, j], S[i + 1, j])) for i, j in zip(ii[o], jj[o])]
    if not out: i, j = np.unravel_index(np.argmax(S), S.shape); out = [(float(j - R), float(i - R))]
    return out
def _pre(X): return X - nd.grey_opening(nd.gaussian_filter(X, 0.7), size=5)
_ST = ((1.5, 6, 6.0), (0.8, 6, 5.5), (0.0, 6, 5.5))
def _lk(A, B, p, st=None):
    for sg, its, s in (st or _ST):
        a = nd.gaussian_filter(A, sg) if sg else A; b = nd.gaussian_filter(B, sg) if sg else B
        w0 = np.exp(-_R2 / (2 * s * s)); ay, ax = np.gradient(a)
        for _ in range(its):
            U = p[0] + p[1] * _x + p[2] * _y; V = p[3] + p[4] * _x + p[5] * _y; yy, xx = _Y + V, _X + U
            bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest'); by, bx = np.gradient(bw)
            gx = 0.5 * (ax + bx); gy = 0.5 * (ay + by); r = bw - a
            ins = (yy >= 0) & (yy <= N - 1) & (xx >= 0) & (xx <= N - 1)
            sc = np.sqrt((w0 * r * r).sum() / w0.sum()) + 1e-9; w = (w0 * ins / (1 + (r / (2 * sc)) ** 2)).ravel()
            J = np.stack([gx, gx * _x, gx * _y, gy, gy * _x, gy * _y], -1).reshape(-1, 6)
            H = J.T @ (J * w[:, None]); H += np.eye(6) * (1e-4 * np.trace(H) + 1e-12)
            dp = -np.linalg.solve(H, J.T @ (w * r.ravel())); dp[[0, 3]] = np.clip(dp[[0, 3]], -1, 1); dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -.5, .5)
            p = p + dp
            if abs(dp[0]) + abs(dp[3]) < 1e-3: break
    return p
_W0 = np.exp(-_R2 / (2 * 5.5 ** 2)); _W1 = np.exp(-_R2 / (2 * 9.0 ** 2)); TAU = 0.05
def _cost(A, B, p, W):
    U = p[0] + p[1] * _x + p[2] * _y; V = p[3] + p[4] * _x + p[5] * _y
    bw = nd.map_coordinates(B, [_Y + V, _X + U], order=3, mode='nearest'); r = bw - A
    sc = np.sqrt((W * (A * A)).sum() / W.sum()) + 1e-9
    return float((W * np.log1p((r / (2 * sc)) ** 2)).sum() / W.sum())
def _one(A, B, g):
    st = [g.copy()] if "guide" in MODE else []
    if "peaks" in MODE: st += [np.array([u0, 0, 0, v0, 0, 0], float) for u0, v0 in _cands(A, B)]
    best = None
    for p0 in st:
        p = _lk(A, B, p0)
        e = _cost(A, B, p, _W0) + _cost(A, B, p, _W1) + LAM * 0.05 * ((p[0] - g[0]) ** 2 + (p[3] - g[3]) ** 2)
        if best is None or e < best[0] - 1e-9: best = (e, p)
    p = best[1]; q = _lk(A, B, p.copy(), ((0.0, 6, 7.5),)); d = np.hypot(q[0] - p[0], q[3] - p[3]); k = np.exp(-(d / TAU) ** 2)
    return np.array([k * q[0] + (1 - k) * p[0], k * q[3] + (1 - k) * p[3]])
def estimate(A, B, G):
    A = np.asarray(A, float); B = np.asarray(B, float); G = np.asarray(G, float)
    g = _guide(np.clip(A - G, 0, None), np.clip(B - G, 0, None))
    a = _pre((A - G)[40:88, 40:88]); b = _pre((B - G)[40:88, 40:88])
    r = _one(a, b, g)
    return float(r[0]), float(r[1])
