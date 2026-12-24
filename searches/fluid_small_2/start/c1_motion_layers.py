import numpy as np
# idea: motion-layer segmentation: candidate motions from correlation peaks, per-pixel layer assignment, refine only the layer that owns the centre
from scipy import ndimage as nd

def _p3(l, m, r):
    d = l - 2*m + r
    return 0.0 if d >= 0 else float(np.clip(0.5*(l - r)/d, -0.5, 0.5))

def _cands(a, b, R=8, k=5):
    n, m = a.shape
    c = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a))*np.fft.fft2(b)).real)
    S = c[n//2-R:n//2+R+1, m//2-R:m//2+R+1]
    pk = (S == nd.maximum_filter(S, size=3)) & (S > 0.2*S.max())
    ii, jj = np.nonzero(pk); o = np.argsort(-S[ii, jj])[:k]
    out = []
    for i, j in zip(ii[o], jj[o]):
        i = min(max(i, 1), 2*R-1); j = min(max(j, 1), 2*R-1)
        out.append((j-R+_p3(S[i, j-1], S[i, j], S[i, j+1]), i-R+_p3(S[i-1, j], S[i, j], S[i+1, j])))
    return out

def estimate(A, B):
    A = np.asarray(A, float); B = np.asarray(B, float)
    n, m = A.shape
    Y, X = np.mgrid[:n, :m].astype(float)
    r2 = (X-(m-1)/2)**2 + (Y-(n-1)/2)**2
    a0 = A - A.mean(); b0 = B - B.mean()
    C = _cands(a0, b0)
    for d in _cands(a0*np.exp(-r2/(2*25.0)), b0, k=2):
        if all(np.hypot(d[0]-e[0], d[1]-e[1]) > 0.7 for e in C):
            C.append(d)
    if not C:
        C = [(0.0, 0.0)]
    E = []
    for u, v in C:
        bw = nd.map_coordinates(B, [Y+v, X+u], order=1, mode='nearest')
        E.append(nd.gaussian_filter((bw-A)**2, 2.0)/(nd.gaussian_filter(A*A+bw*bw, 2.0)+1e-6))
    lab = np.argmin(np.array(E), 0)
    tex = nd.gaussian_filter(a0*a0, 2.0)*np.exp(-r2/(2*16.0))
    k = int(np.argmax([(tex*(lab == q)).sum() for q in range(len(C))]))
    W0 = nd.gaussian_filter((lab == k).astype(float), 1.0)*np.exp(-r2/(2*10.0**2))
    a = nd.gaussian_filter(A, 0.6); b = nd.gaussian_filter(B, 0.6)
    ay, ax = np.gradient(a)
    u, v = C[k]
    for _ in range(12):
        bw = nd.map_coordinates(b, [Y+v, X+u], order=3, mode='nearest')
        by, bx = np.gradient(bw)
        gx = 0.5*(ax+bx); gy = 0.5*(ay+by); r = bw - a
        sc = np.sqrt((W0*r*r).sum()/(W0.sum()+1e-12)) + 1e-9
        w = W0/(1+(r/(2*sc))**2)
        H = np.array([[(w*gx*gx).sum(), (w*gx*gy).sum()], [(w*gx*gy).sum(), (w*gy*gy).sum()]])
        g = np.array([(w*gx*r).sum(), (w*gy*r).sum()])
        du, dv = np.clip(-np.linalg.solve(H + 1e-9*np.eye(2)*(np.trace(H)+1), g), -1, 1)
        u += du; v += dv
        if abs(du) + abs(dv) < 1e-4:
            break
    return float(u), float(v)
