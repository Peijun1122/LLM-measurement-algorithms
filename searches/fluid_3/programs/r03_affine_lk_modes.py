import numpy as np
from scipy import ndimage as nd
# idea: background G removed, local contrast normalised; affine robust Lucas-Kanade (Gaussian window sigma 7, no smoothing in the last stage) started from every correlation peak; the converged mode with the highest normalised matched energy is the answer
SIG = 7.0; P = 99.0; NK = 4; REL = 0.3
S1 = 1.0; CS = 8.0
N = 128; C = 63.5
YY, XX = np.mgrid[:N, :N].astype(float); R2 = (XX - C) ** 2 + (YY - C) ** 2
def _norm(I):
    h = I - nd.gaussian_filter(I, 3.0)
    s = np.sqrt(nd.gaussian_filter(h * h, 4.0))
    return h / (s + 0.25 * np.sqrt((h * h).mean()) + 1e-9)
def _grad(I):
    gy = np.zeros_like(I); gx = np.zeros_like(I)
    gy[1:-1] = 0.5 * (I[2:] - I[:-2]); gx[:, 1:-1] = 0.5 * (I[:, 2:] - I[:, :-2]); return gy, gx
def _p3(l, m, r):
    d = l - 2 * m + r
    return 0.0 if d >= 0 else float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
class LK:
    def __init__(self, a, b): self.a = a; self.cb = nd.spline_filter(b, 3, mode='mirror'); self.ag = _grad(a)
    def run(self, p, s, its=8, tol=1e-3):
        h = int(min(63, np.ceil(3 * s) + 2)); sl = slice(64 - h, 64 + h)
        y = YY[sl, sl]; x = XX[sl, sl]; xs = (x - C) / 10; ys = (y - C) / 10
        W = np.exp(-((x - C) ** 2 + (y - C) ** 2) / (2 * s * s)); W[0] = W[-1] = W[:, 0] = W[:, -1] = 0
        a = self.a[sl, sl]; ay, ax = self.ag[0][sl, sl], self.ag[1][sl, sl]; p = np.array(p, float)
        for it in range(its + 1):
            bw = nd.map_coordinates(self.cb, [y + p[3] + p[4] * xs + p[5] * ys, x + p[0] + p[1] * xs + p[2] * ys], order=3, mode='mirror', prefilter=False)
            if it == its: break
            by, bx = _grad(bw); gx = 0.5 * (ax + bx); gy = 0.5 * (ay + by); r = bw - a
            sc = np.sqrt((W * r * r).sum() / W.sum()) + 1e-9; w = W / (1 + (r / (2 * sc)) ** 2)
            J = np.stack([gx, gx * xs, gx * ys, gy, gy * xs, gy * ys], -1).reshape(-1, 6)
            wr = w.ravel(); H = J.T @ (J * wr[:, None]); H += np.eye(6) * (1e-6 * np.trace(H) + 1e-12)
            dp = -np.linalg.solve(H, J.T @ (wr * r.ravel()))
            dp[[0, 3]] = np.clip(dp[[0, 3]], -1, 1); dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -.5, .5)
            p = p + dp
            if abs(dp[0]) + abs(dp[3]) < tol: break
        q = (W * a * bw).sum() / np.sqrt((W * a * a).sum() * (W * bw * bw).sum() + 1e-12)
        return p, q
def _cands(a, b, s, R=10):
    W = np.exp(-R2 / (2 * s * s))
    S = np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(a * W)) * np.fft.rfft2(b), s=(N, N)))[64 - R:65 + R, 64 - R:65 + R] \
        + np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(b * W)) * np.fft.rfft2(a), s=(N, N)))[64 - R:65 + R, 64 - R:65 + R][::-1, ::-1]
    pk = (S == nd.maximum_filter(S, 3)) & (S >= REL * S.max()); pk[[0, -1]] = False; pk[:, [0, -1]] = False
    ii, jj = np.nonzero(pk); o = np.argsort(-S[ii, jj])[:NK]
    out = []
    for i, j in zip(ii[o], jj[o]):
        out.append(np.array([j - R + _p3(S[i, j - 1], S[i, j], S[i, j + 1]), 0, 0, i - R + _p3(S[i - 1, j], S[i, j], S[i + 1, j]), 0, 0]))
    return out or [np.zeros(6)]
def estimate(A, B, G):
    a0 = _norm(A - G); b0 = _norm(B - G)
    L1 = LK(nd.gaussian_filter(a0, S1), nd.gaussian_filter(b0, S1)); L = LK(a0, b0)
    modes = []
    for p0 in _cands(a0, b0, CS):
        p, _ = L1.run(p0, SIG, 8, 0.01); p, q = L.run(p, SIG, 10, 1e-3)
        if any(np.hypot(p[0] - m[0][0], p[3] - m[0][3]) < 0.5 for m in modes):
            for m in modes:
                if np.hypot(p[0] - m[0][0], p[3] - m[0][3]) < 0.5 and q > m[1]: m[0], m[1] = p, q
            continue
        modes.append([p, q])
    qs = np.array([max(m[1], 1e-6) for m in modes])
    if P > 50: w = (qs == qs.max()).astype(float)
    else: w = (qs / qs.max()) ** P
    w /= w.sum(); u = sum(wk * m[0][0] for wk, m in zip(w, modes)); v = sum(wk * m[0][3] for wk, m in zip(w, modes))
    return float(u), float(v)
