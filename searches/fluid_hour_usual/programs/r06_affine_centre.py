import numpy as np
from scipy import ndimage as nd
# r06: r02, then the winning candidate is refined by a centre-weighted (sigma 8) affine Lucas-Kanade (cubic-spline warp); the affine value at the centre is reported
# map (+-10 px); each candidate refined by iterative Fourier-shift window shifting with a centre Gaussian (sigma 8) and a
# 3-point Gaussian peak fit; the candidate with the best centre-weighted (sigma 7) normalised correlation wins.
N = 128; C = 63.5
Y, X = np.mgrid[:N, :N].astype(float); R2 = (X-C)**2 + (Y-C)**2
KY = np.fft.fftfreq(N)[:, None]; KX = np.fft.rfftfreq(N)[None, :]
def gw(s): return np.exp(-R2/(2*s*s))
W10, W8, W7 = gw(10.), gw(8.), gw(7.)

def prep(I, G):
    h = I - G
    return h - nd.gaussian_filter(h, 4.0)

def shift(Fb, d):                      # returns b(x + d)
    return np.fft.irfft2(Fb*np.exp(2j*np.pi*(KX*d[0] + KY*d[1])), s=(N, N))

def xc(f, g):                          # c(d) = sum f(x) g(x+d), d centred at index 64
    return np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(f))*np.fft.rfft2(g), s=(N, N)))

def g3(l, m, r):
    l, m, r = (max(v, 1e-6*abs(m)+1e-12) for v in (l, m, r))
    L, M, Rr = np.log(l), np.log(m), np.log(r); d = L - 2*M + Rr
    return 0.0 if d >= 0 else float(np.clip(0.5*(L - Rr)/d, -0.6, 0.6))

def ncc(a, bs, W):
    return (W*a*bs).sum()/np.sqrt((W*a*a).sum()*(W*bs*bs).sum() + 1e-12)

def refine(a, Fb, d, W, its=5):
    d = np.array(d, float)
    for _ in range(its):
        bs = shift(Fb, d)
        c = xc(a*W, bs)[62:67, 62:67]
        i, j = np.unravel_index(np.argmax(c), c.shape); i = min(max(i, 1), 3); j = min(max(j, 1), 3)
        du = j-2 + g3(c[i, j-1], c[i, j], c[i, j+1]); dv = i-2 + g3(c[i-1, j], c[i, j], c[i+1, j])
        d += (du, dv)
        if abs(du) + abs(dv) < 2e-3: break
    return d


P3 = np.stack([np.ones(N*N), ((X-C)/10).ravel(), ((Y-C)/10).ravel()])
def affine(a, b, d, W, its=8):
    cb = nd.spline_filter(b, 3, mode='mirror'); p = np.array([d[0], 0, 0, d[1], 0, 0], float)
    ay, ax = np.gradient(a); xs = (X-C)/10; ys = (Y-C)/10
    for _ in range(its):
        U = p[0]+p[1]*xs+p[2]*ys; V = p[3]+p[4]*xs+p[5]*ys
        bw = nd.map_coordinates(cb, [Y+V, X+U], order=3, mode='mirror', prefilter=False)
        by, bx = np.gradient(bw); gx = 0.5*(ax+bx).ravel(); gy = 0.5*(ay+by).ravel(); r = (bw-a).ravel(); w = W.ravel()
        J = np.vstack([P3*gx, P3*gy])
        H = (J*w) @ J.T; H += np.eye(6)*(1e-4*np.trace(H)+1e-12); g = (J*w) @ r
        dp = -np.linalg.solve(H, g); dp[[0, 3]] = np.clip(dp[[0, 3]], -1, 1); dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -.5, .5); p += dp
        if abs(dp[0])+abs(dp[3]) < 1e-3: break
    return np.array([p[0], p[3]])

def estimate(A, B, G):
    a = prep(np.asarray(A, float), G); b = prep(np.asarray(B, float), G)
    R = 10
    c = xc(a*W10, b); e = xc(W10, b*b)
    S = c/np.sqrt(np.maximum(e, 1e-12)*(W10*a*a).sum())
    S = S[64-R:65+R, 64-R:65+R]
    pk = (S == nd.maximum_filter(S, 3)) & (S >= 0.5*S.max())
    ii, jj = np.nonzero(pk); o = np.argsort(-S[ii, jj])[:3]
    Fb = np.fft.rfft2(b); best = None
    for k in o:
        d = refine(a, Fb, (jj[k]-R, ii[k]-R), W8)
        q = ncc(a, shift(Fb, d), W7)
        if best is None or q > best[0]: best = (q, d)
    d = affine(a, b, best[1], W8)
    if np.hypot(*(d-best[1])) > 1.0: d = best[1]
    return float(d[0]), float(d[1])
