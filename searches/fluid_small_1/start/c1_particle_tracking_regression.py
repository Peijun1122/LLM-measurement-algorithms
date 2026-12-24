import numpy as np
# idea: particle tracking (detect, Gaussian sub-pixel locate, mutual nearest-neighbour match with model predictor) + robust locally weighted linear regression to the centre
from scipy import ndimage as nd

def _p3(l, m, r):
    d = l - 2*m + r
    return 0.0 if d >= 0 else float(np.clip(0.5*(l - r)/d, -0.5, 0.5))

def _init(A, B, s=8.0, R=8):
    n, m = A.shape
    y, x = np.mgrid[:n, :m]
    w = np.exp(-((x-(m-1)/2)**2 + (y-(n-1)/2)**2)/(2*s*s))
    a = (A - A.mean())*w; b = B - B.mean()
    c = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a))*np.fft.fft2(b)).real)
    S = c[n//2-R:n//2+R+1, m//2-R:m//2+R+1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    i = min(max(i, 1), 2*R-1); j = min(max(j, 1), 2*R-1)
    return j-R+_p3(S[i, j-1], S[i, j], S[i, j+1]), i-R+_p3(S[i-1, j], S[i, j], S[i+1, j])

def _peaks(I):
    g = nd.gaussian_filter(I, 0.7)
    h = g - np.median(g)
    thr = max(0.5*h.std(), 1e-6)
    pk = (g == nd.maximum_filter(g, size=3)) & (h > thr)
    pk[0, :] = pk[-1, :] = pk[:, 0] = pk[:, -1] = False
    i, j = np.nonzero(pk)
    L = np.log(np.maximum(h, 0.01*thr))
    def sub(l, c, r):
        d = l - 2*c + r
        return np.where(d < 0, np.clip(0.5*(l-r)/np.where(d < 0, d, -1.0), -.5, .5), 0.0)
    dx = sub(L[i, j-1], L[i, j], L[i, j+1]); dy = sub(L[i-1, j], L[i, j], L[i+1, j])
    return np.column_stack([j+dx, i+dy])

def estimate(A, B):
    A = np.asarray(A, float); B = np.asarray(B, float)
    n, m = A.shape; c = np.array([(m-1)/2, (n-1)/2])
    u0, v0 = _init(A, B)
    PA = _peaks(A); PB = _peaks(B)
    if len(PA) < 3 or len(PB) < 3:
        return float(u0), float(v0)
    P = np.array([[u0, 0, 0], [v0, 0, 0]], float)
    Xd = np.column_stack([np.ones(len(PA)), (PA-c)/10])
    idx = np.arange(len(PA))
    for s, rad in ((6, 2.5), (7, 1.8), (8, 1.3), (9, 1.0), (9, 1.0)):
        pred = PA + Xd @ P.T
        D = ((pred[:, None, :]-PB[None, :, :])**2).sum(-1)
        jb = D.argmin(1); ia = D.argmin(0)
        ok = (ia[jb] == idx) & (D[idx, jb] < rad*rad)
        if ok.sum() < 3:
            break
        d = PB[jb[ok]] - PA[ok]; Xo = Xd[ok]
        w0 = np.exp(-((PA[ok]-c)**2).sum(1)/(2*s*s)); w = w0.copy()
        lam = np.diag([0, 1, 1])*0.05*w0.sum() + 1e-12*np.eye(3)
        for _ in range(4):
            M = Xo.T @ (Xo*w[:, None]) + lam
            coef = np.linalg.solve(M, Xo.T @ (d*w[:, None]))
            r = np.linalg.norm(d - Xo @ coef, axis=1)
            sc = max(1.4826*np.median(r[w0 > 0.1*w0.max()]), 0.05)
            w = w0/(1+(r/(2.5*sc))**2)
        P = coef.T
    return float(P[0, 0]), float(P[1, 0])
