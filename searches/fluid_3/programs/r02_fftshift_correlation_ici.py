import numpy as np
from scipy import ndimage as nd
# idea: background G removed, high-passed; translation-only correlation refined by exact Fourier (sinc) shifting of
# both images by -+e/2 until the correlation peak sits at zero lag (no peak locking, exact response to a push);
# done for Gaussian windows of several sizes, the wider answer accepted softly only while it agrees with the narrower
# ones within their estimated noise (intersection of confidence intervals).
N = 128; C = 63.5
YY, XX = np.mgrid[:N, :N].astype(float)
R2 = (XX - C) ** 2 + (YY - C) ** 2
K = np.fft.fftfreq(N)
SCALES = (4.5, 6.0, 8.0, 11.0, 15.0)
GAM = 2.5

def _pre(I):
    h = I - nd.gaussian_filter(I, 4.0)
    return nd.gaussian_filter(h, 0.7)

def _p3(l, m, r):
    d = l - 2 * m + r
    return 0.0 if d >= 0 else float(np.clip(0.5 * (l - r) / d, -0.6, 0.6))

class Corr:
    def __init__(self, a, b):
        self.a, self.b = a, b
        self.Fa = np.fft.fft2(a); self.Fb = np.fft.fft2(b)
    def shifted(self, e):
        ph = np.exp(-2j * np.pi * (K[None, :] * e[0] + K[:, None] * e[1]) / 2)
        as_ = np.fft.ifft2(self.Fa * ph).real; bs = np.fft.ifft2(self.Fb * np.conj(ph)).real
        return as_, bs
    def refine(self, e, s, its=8, tol=2e-3):
        W = np.exp(-R2 / (2 * s * s)); e = np.array(e, float)
        for it in range(its):
            as_, bs = self.shifted(e)
            wa = W * as_
            c = np.empty((3, 3))
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    c[i + 1, j + 1] = np.sum(wa * np.roll(bs, (-i, -j), (0, 1)))
            i, j = np.unravel_index(np.argmax(c), c.shape)
            if i != 1 or j != 1:
                du, dv = j - 1, i - 1
            else:
                du = _p3(c[1, 0], c[1, 1], c[1, 2]); dv = _p3(c[0, 1], c[1, 1], c[2, 1])
            e = e + np.array([du, dv])
            if abs(du) + abs(dv) < tol:
                break
        # noise estimate (translation least squares)
        r = bs - as_; gy, gx = np.gradient(0.5 * (as_ + bs))
        var = np.array([np.sum(W ** 2 * r ** 2 * gx ** 2) / (np.sum(W * gx ** 2) ** 2 + 1e-12),
                        np.sum(W ** 2 * r ** 2 * gy ** 2) / (np.sum(W * gy ** 2) ** 2 + 1e-12)])
        rho = c[1, 1] / np.sqrt(np.sum(W * as_ ** 2) * np.sum(W * bs ** 2) + 1e-12)
        return e, var, rho

def _cands(a, b, s=8.0, R=10, k=3):
    w = np.exp(-R2 / (2 * s * s))
    c = np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(a * w)) * np.fft.rfft2(b), s=(N, N)))
    S = c[64 - R:64 + R + 1, 64 - R:64 + R + 1]
    pk = (S == nd.maximum_filter(S, size=3)) & (S > 0.5 * S.max())
    pk[[0, -1], :] = False; pk[:, [0, -1]] = False
    ii, jj = np.nonzero(pk); o = np.argsort(-S[ii, jj])[:k]
    out = [(float(j - R), float(i - R)) for i, j in zip(ii[o], jj[o])]
    return out or [(0.0, 0.0)]

def estimate(A, B, G):
    a = _pre(A - G); b = _pre(B - G)
    Co = Corr(a, b)
    best = None
    for u0, v0 in _cands(a, b):
        e, var, rho = Co.refine((u0, v0), 8.0, its=6, tol=0.01)
        if best is None or rho > best[0]:
            best = (rho, e)
    e0 = best[1]
    est = [Co.refine(e0, s)[:2] for s in SCALES]
    cur, cv = est[0]; lam = 1.0
    for e, v in est[1:]:
        d2 = np.sum((e - cur) ** 2 / (GAM ** 2 * (v + cv) + 1e-6))
        lam *= np.exp(-d2)
        cur = lam * e + (1 - lam) * cur; cv = lam * v + (1 - lam) * cv
    return float(cur[0]), float(cur[1])
