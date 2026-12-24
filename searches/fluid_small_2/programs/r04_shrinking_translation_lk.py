import numpy as np
# idea: local contrast normalisation + wide correlation peak (+-9 px), then robust translation-only Lucas-Kanade
# whose Gaussian weight shrinks towards the centre over a coarse-to-fine schedule (sigma 6 -> 5 -> 4 px),
# so the final answer is carried by the particles nearest the centre and no gradient model links it to the surroundings
from scipy import ndimage as nd

N = 48
Y, X = np.mgrid[:N, :N].astype(float)
R2 = (X-23.5)**2 + (Y-23.5)**2

def _norm(I):
    h = I - nd.gaussian_filter(I, 3.0)
    s = np.sqrt(nd.gaussian_filter(h*h, 4.0))
    return h/(s + 0.25*np.sqrt((h*h).mean()) + 1e-9)

def _p3(l, m, r):
    d = l - 2*m + r
    return 0.0 if d >= 0 else float(np.clip(0.5*(l - r)/d, -0.5, 0.5))

def _init(a, b, R=9):
    w = np.exp(-R2/(2*8.0**2))
    c = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a*w))*np.fft.fft2(b)).real)
    S = c[24-R:25+R, 24-R:25+R]
    i, j = np.unravel_index(np.argmax(S), S.shape); i = min(max(i, 1), 2*R-1); j = min(max(j, 1), 2*R-1)
    return j-R+_p3(S[i, j-1], S[i, j], S[i, j+1]), i-R+_p3(S[i-1, j], S[i, j], S[i+1, j])

def _lk(a, b, u, v, s, its):
    w0 = np.exp(-R2/(2*s*s)); ay, ax = np.gradient(a)
    for _ in range(its):
        yy, xx = Y+v, X+u
        bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
        by, bx = np.gradient(bw)
        gx = 0.5*(ax+bx); gy = 0.5*(ay+by); r = bw - a
        ins = (yy >= 0) & (yy <= N-1) & (xx >= 0) & (xx <= N-1)
        sc = np.sqrt((w0*r*r).sum()/w0.sum()) + 1e-9
        w = w0*ins/(1+(r/(2*sc))**2)
        H = np.array([[(w*gx*gx).sum(), (w*gx*gy).sum()], [(w*gx*gy).sum(), (w*gy*gy).sum()]])
        H += np.eye(2)*(1e-4*np.trace(H) + 1e-12)
        du, dv = np.clip(-np.linalg.solve(H, [(w*gx*r).sum(), (w*gy*r).sum()]), -1, 1)
        u += du; v += dv
        if abs(du) + abs(dv) < 1e-3: break
    return u, v

def estimate(A, B):
    A = np.asarray(A, float); B = np.asarray(B, float)
    a0 = _norm(A); b0 = _norm(B)
    u, v = _init(a0, b0)
    for sg, its, s in ((1.2, 6, 6.0), (0.7, 6, 5.0), (0.0, 5, 4.0)):
        a = nd.gaussian_filter(a0, sg) if sg else a0; b = nd.gaussian_filter(b0, sg) if sg else b0
        u, v = _lk(a, b, u, v, s, its)
    return float(u), float(v)
