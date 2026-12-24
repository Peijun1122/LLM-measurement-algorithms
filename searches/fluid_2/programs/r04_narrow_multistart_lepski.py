import numpy as np
from scipy import ndimage as nd
# idea: background G removed, high-pass + blur 0.6; candidates = 4 peaks of a narrow (sigma 6) centre correlation; robust affine
# Lucas-Kanade (sigma 5, only B warped) from each; keep the lowest centre matching cost; then widen the window to sigma 8 and 12
# while the wider answer agrees with all narrower ones within 2 standard errors (soft, Lepski-type): wide support only in uniform flow.
N = 128; C = 63.5
Yf, Xf = np.mgrid[:N, :N].astype(float)
SM = 0.6; SW = 5; CS = 6; K = 4; REL = 0.2
SCOST = 5; KAP = 2; WIDE = [8.0, 12.0]
GF = 1; CW = 0
_G = {}
def grid(s):
    h = int(3 * s) + 2
    if h not in _G:
        sl = slice(64 - h, 64 + h); Y, X = Yf[sl, sl], Xf[sl, sl]; x = (X - C) / 10; y = (Y - C) / 10; R2 = (X - C) ** 2 + (Y - C) ** 2
        _G[h] = (sl, Y, X, x, y, R2)
    return _G[h]

def pre(I, G):
    h = I - GF * G
    h = h - nd.gaussian_filter(h, 4.0)
    return nd.gaussian_filter(h, SM) if SM > 0 else h

def p3(l, m, r):
    d = l - 2 * m + r
    return 0.0 if d >= 0 else float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))

def cands(a, b, s, k, R=12):
    w = np.exp(-((Yf - C) ** 2 + (Xf - C) ** 2) / (2 * s * s))
    aw = (a - (a * w).sum() / w.sum()) * w
    c = np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(aw)) * np.fft.rfft2(b - b.mean()), s=(N, N)))
    S = c[64 - R:64 + R + 1, 64 - R:64 + R + 1]
    pk = (S == nd.maximum_filter(S, size=3)) & (S > REL * S.max()); pk[[0, -1], :] = False; pk[:, [0, -1]] = False
    ii, jj = np.nonzero(pk); o = np.argsort(-S[ii, jj])[:k]; out = []
    for i, j in zip(ii[o], jj[o]):
        out.append((j - R + p3(S[i, j - 1], S[i, j], S[i, j + 1]), i - R + p3(S[i - 1, j], S[i, j], S[i + 1, j])))
    return out

def lk(a, cb, p, s, its=15):
    sl, Y, X, x, y, R2 = grid(s); a = a[sl, sl]
    w0 = np.exp(-R2 / (2 * s * s)); ay, ax = np.gradient(a)
    for _ in range(its):
        U = p[0] + p[1] * x + p[2] * y; V = p[3] + p[4] * x + p[5] * y
        bw = nd.map_coordinates(cb, [Y + V, X + U], order=3, mode='nearest', prefilter=False)
        by, bx = np.gradient(bw); gx = 0.5 * (ax + bx); gy = 0.5 * (ay + by); r = bw - a
        sc = np.sqrt((w0 * r * r).sum() / w0.sum()) + 1e-9
        w = (w0 / (1 + (r / (3 * sc)) ** 2)).ravel()
        J = np.stack([gx, gx * x, gx * y, gy, gy * x, gy * y], -1).reshape(-1, 6)
        Hm = J.T @ (J * w[:, None]); Hm += np.eye(6) * (1e-4 * np.trace(Hm) + 1e-12)
        g = J.T @ (w * r.ravel())
        dp = -np.linalg.solve(Hm, g)
        dp[[0, 3]] = np.clip(dp[[0, 3]], -1, 1); dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -.5, .5)
        p = p + dp
        if abs(dp[0]) + abs(dp[3]) < 1e-4: break
    Hi = np.linalg.inv(Hm); M = (J * (w * r.ravel())[:, None]); cov = Hi @ (M.T @ M) @ Hi
    return p, np.sqrt(cov[0, 0] + cov[3, 3])

def cost(a, cb, p, s):
    sl, Y, X, x, y, R2 = grid(s); a = a[sl, sl]
    W = np.exp(-R2 / (2 * s * s))
    U = p[0] + p[1] * x + p[2] * y; V = p[3] + p[4] * x + p[5] * y
    bw = nd.map_coordinates(cb, [Y + V, X + U], order=3, mode='nearest', prefilter=False)
    return (W * (bw - a) ** 2).sum() / ((W * (a * a + bw * bw)).sum() + 1e-9)

def estimate(A, B, G):
    A = np.asarray(A, float); B = np.asarray(B, float); G = np.asarray(G, float)
    a = pre(A, G); b = pre(B, G)
    cb = nd.spline_filter(b, 3, mode='nearest')
    best = None
    cs = cands(a, b, CS, K)
    if CW > 0: cs += cands(a, b, CW, 2)
    for u0 in cs:
        p, se = lk(a, cb, np.array([u0[0], 0, 0, u0[1], 0, 0]), SW)
        e = cost(a, cb, p, SCOST)
        if best is None or e < best[0]: best = (e, p, se)
    p, se = best[1], best[2]
    acc = [(p[[0, 3]], se)]; out = p[[0, 3]].copy()
    for s in WIDE:
        q, sq = lk(a, cb, p.copy(), s)
        t = q[[0, 3]]
        z = max(np.sum((t - tj) ** 2) / (KAP * KAP * sj * sj + 1e-12) for tj, sj in acc)
        k = np.exp(-z)
        out = k * t + (1 - k) * out
        if k < 0.5: break
        acc.append((t, sq)); p = q
    return float(out[0]), float(out[1])
