import numpy as np
from scipy import ndimage as nd
# idea: background G removed, local contrast normalised; affine Lucas-Kanade at the centre at several Gaussian
# window sizes (narrow -> wide), each warm-started from the previous; the wider answer is accepted only while it
# agrees with the narrower ones within their estimated noise (intersection of confidence intervals), softly.
N = 128; C = 63.5
YY, XX = np.mgrid[:N, :N].astype(float)
SCALES = (4.0, 5.5, 7.5, 10.0, 14.0, 20.0)
GAM = 2.5

def _norm(I):
    h = I - nd.gaussian_filter(I, 3.0)
    s = np.sqrt(nd.gaussian_filter(h * h, 6.0))
    return h / (s + 0.3 * np.sqrt((h * h).mean()) + 1e-9)

def _cands(a, b, s=12.0, R=10, k=3):
    w = np.exp(-((XX - C) ** 2 + (YY - C) ** 2) / (2 * s * s))
    fa = np.fft.rfft2(a * w); fb = np.fft.rfft2(b)
    c = np.fft.fftshift(np.fft.irfft2(np.conj(fa) * fb, s=(N, N)))
    S = c[64 - R:64 + R + 1, 64 - R:64 + R + 1]
    pk = (S == nd.maximum_filter(S, size=3)) & (S > 0.4 * S.max())
    pk[[0, -1], :] = False; pk[:, [0, -1]] = False
    ii, jj = np.nonzero(pk); o = np.argsort(-S[ii, jj])[:k]
    out = []
    for i, j in zip(ii[o], jj[o]):
        def p3(l, m, r):
            d = l - 2 * m + r
            return 0.0 if d >= 0 else float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
        out.append((j - R + p3(S[i, j - 1], S[i, j], S[i, j + 1]), i - R + p3(S[i - 1, j], S[i, j], S[i + 1, j])))
    if not out:
        out = [(0.0, 0.0)]
    return out

def _grad(I):
    gy = np.zeros_like(I); gx = np.zeros_like(I)
    gy[1:-1] = 0.5 * (I[2:] - I[:-2]); gx[:, 1:-1] = 0.5 * (I[:, 2:] - I[:, :-2])
    return gy, gx

class LK:
    def __init__(self, a, b):
        self.a = a; self.cb = nd.spline_filter(b, 3, mode='mirror'); self.ag = _grad(a)
    def run(self, p, s, its=8, tol=1e-3):
        h = int(min(63, np.ceil(3 * s) + 2)); sl = slice(64 - h, 64 + h)
        y = YY[sl, sl]; x = XX[sl, sl]; xs = (x - C) / 10; ys = (y - C) / 10
        W = np.exp(-((x - C) ** 2 + (y - C) ** 2) / (2 * s * s))
        a = self.a[sl, sl]; ay, ax = self.ag[0][sl, sl], self.ag[1][sl, sl]
        cov = None
        for it in range(its):
            U = p[0] + p[1] * xs + p[2] * ys; V = p[3] + p[4] * xs + p[5] * ys
            yy = y + V; xx = x + U
            bw = nd.map_coordinates(self.cb, [yy, xx], order=3, mode='mirror', prefilter=False)
            by, bx = _grad(bw)
            gx = 0.5 * (ax + bx); gy = 0.5 * (ay + by); r = bw - a
            ins = (yy >= 1) & (yy <= N - 2) & (xx >= 1) & (xx <= N - 2)
            Wi = W * ins; Wi[0] = Wi[-1] = Wi[:, 0] = Wi[:, -1] = 0
            sc = np.sqrt((Wi * r * r).sum() / Wi.sum()) + 1e-9
            w = Wi / (1 + (r / (2 * sc)) ** 2)
            J = np.stack([gx, gx * xs, gx * ys, gy, gy * xs, gy * ys], -1).reshape(-1, 6)
            wr = w.ravel(); rr = r.ravel()
            H = J.T @ (J * wr[:, None]); H += np.eye(6) * (1e-6 * np.trace(H) + 1e-12)
            Hi = np.linalg.inv(H)
            dp = -Hi @ (J.T @ (wr * rr))
            dp[[0, 3]] = np.clip(dp[[0, 3]], -1, 1); dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -.5, .5)
            p = p + dp
            if abs(dp[0]) + abs(dp[3]) < tol:
                break
        M = J.T @ (J * (wr * rr) [:, None] ** 2)
        cov = Hi @ M @ Hi
        cost = float((Wi * np.log1p((r / (2 * sc)) ** 2)).sum() / Wi.sum())
        return p, cov, cost

def estimate(A, B, G):
    a = _norm(A - G); b = _norm(B - G)
    a1 = nd.gaussian_filter(a, 1.0); b1 = nd.gaussian_filter(b, 1.0)
    L1 = LK(a1, b1)
    best = None
    for u0, v0 in _cands(a, b):
        p, cov, cost = L1.run(np.array([u0, 0, 0, v0, 0, 0], float), 8.0, its=10, tol=0.01)
        if best is None or cost < best[0]:
            best = (cost, p)
    p0 = best[1]
    a2 = nd.gaussian_filter(a, 0.6); b2 = nd.gaussian_filter(b, 0.6)
    L = LK(a2, b2)
    p = L.run(p0, 7.5, its=6)[0]
    est = []
    for s in SCALES:
        q, cov, _ = L.run(p.copy(), s, its=6)
        est.append((q[[0, 3]], np.array([cov[0, 0], cov[3, 3]])))
    cur, cv = est[0]; lam = 1.0
    for e, v in est[1:]:
        d2 = np.sum((e - cur) ** 2 / (GAM ** 2 * (v + cv) + 1e-6))
        lam *= np.exp(-d2)
        cur = lam * e + (1 - lam) * cur; cv = lam * v + (1 - lam) * cv
    return float(cur[0]), float(cur[1])
