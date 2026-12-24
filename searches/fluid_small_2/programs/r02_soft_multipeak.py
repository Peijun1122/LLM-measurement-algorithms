import numpy as np
# idea: local contrast normalisation; every strong peak of the centre-weighted correlation is refined by robust
# affine Lucas-Kanade; the answer is the average of the refined candidates weighted by their peak height
# (sharp power law, weight fades to zero continuously at 40% of the top peak) - avoids flipping between layers
from scipy import ndimage as nd

N = 48
Y, X = np.mgrid[:N, :N].astype(float)
x = (X-23.5)/10; y = (Y-23.5)/10; R2 = (x*x+y*y)*100

def _norm(I):
    h = I - nd.gaussian_filter(I, 3.0)
    s = np.sqrt(nd.gaussian_filter(h*h, 4.0))
    return h/(s + 0.25*np.sqrt((h*h).mean()) + 1e-9)

def _p3(l, m, r):
    d = l - 2*m + r
    return 0.0 if d >= 0 else float(np.clip(0.5*(l - r)/d, -0.5, 0.5))

def _cands(a, b, w, R=10, rel=0.4, k=4):
    c = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a*w))*np.fft.fft2(b)).real)
    S = c[24-R:25+R, 24-R:25+R]
    pk = (S == nd.maximum_filter(S, 3)) & (S > rel*S.max())
    ii, jj = np.nonzero(pk); o = np.argsort(-S[ii, jj])[:k]; out = []
    for i, j in zip(ii[o], jj[o]):
        h = S[i, j]
        i = min(max(i, 1), 2*R-1); j = min(max(j, 1), 2*R-1)
        out.append((j-R+_p3(S[i, j-1], S[i, j], S[i, j+1]), i-R+_p3(S[i-1, j], S[i, j], S[i+1, j]), h))
    return out

def _lk(a, b, p, s, its):
    w0 = np.exp(-R2/(2*s*s)); ay, ax = np.gradient(a)
    for _ in range(its):
        U = p[0]+p[1]*x+p[2]*y; V = p[3]+p[4]*x+p[5]*y
        yy, xx = Y+V, X+U
        bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
        by, bx = np.gradient(bw)
        gx = 0.5*(ax+bx); gy = 0.5*(ay+by); r = bw - a
        ins = (yy >= 0) & (yy <= N-1) & (xx >= 0) & (xx <= N-1)
        sc = np.sqrt((w0*r*r).sum()/w0.sum()) + 1e-9
        w = (w0*ins/(1+(r/(2*sc))**2)).ravel()
        J = np.stack([gx, gx*x, gx*y, gy, gy*x, gy*y], -1).reshape(-1, 6)
        H = J.T @ (J*w[:, None]); H += np.eye(6)*(1e-4*np.trace(H) + 1e-12)
        dp = -np.linalg.solve(H, J.T @ (w*r.ravel()))
        dp[[0, 3]] = np.clip(dp[[0, 3]], -1, 1); dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -.5, .5)
        p = p + dp
        if abs(dp[0]) + abs(dp[3]) < 1e-3: break
    return p

def estimate(A, B):
    A = np.asarray(A, float); B = np.asarray(B, float)
    a0 = _norm(A); b0 = _norm(B)
    C = _cands(a0, b0, np.exp(-R2/(2*8.0**2))); hm = max(c[2] for c in C)
    lv = [(nd.gaussian_filter(a0, sg) if sg else a0, nd.gaussian_filter(b0, sg) if sg else b0, its, s)
          for sg, its, s in ((1.2, 5, 6.0), (0.7, 4, 7.0), (0.0, 3, 7.0))]
    res = []; ws = []
    for u, v, h in C:
        wt = (max(h/hm - 0.4, 0)/0.6)**4
        if wt <= 0: continue
        p = np.array([u, 0, 0, v, 0, 0], float)
        for a, b, its, s in lv:
            p = _lk(a, b, p, s, its)
        res.append(p[[0, 3]]); ws.append(wt)
    res = np.array(res); ws = np.array(ws)
    out = (res*ws[:, None]).sum(0)/ws.sum()
    return float(out[0]), float(out[1])
