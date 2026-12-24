import numpy as np
# idea: top-hat background removal; displacement mode = peak of the sum of two normalised correlation planes (central 24x24 box of A, and a wider Gaussian-weighted A, both against the whole of B), so a peak must be supported both at the centre and around it; then robust affine Lucas-Kanade (Gaussian weights) from that peak, falling back to the peak if it drifts
from scipy import ndimage as nd

N = 48
_Y, _X = np.mgrid[:N, :N].astype(float)
_x = (_X - 23.5)/10; _y = (_Y - 23.5)/10

def _box(h, p=6):
    return np.exp(-(np.abs(_X - 23.5)/h)**p - (np.abs(_Y - 23.5)/h)**p)

_WC = _box(12.5)

def _p3(l, m, r):
    d = l - 2*m + r
    return 0.0 if d >= 0 else float(np.clip(0.5*(l - r)/d, -0.5, 0.5))

_WG = np.exp(-((_X-23.5)**2 + (_Y-23.5)**2)/(2*8.0**2))
_WL = np.exp(-((_X-23.5)**2 + (_Y-23.5)**2)/(2*6.5**2))

def _plane(a, bf, w):
    am = (a - (w*a).sum()/w.sum())*w
    c = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(am))*bf).real)
    return c/(np.abs(c).max() + 1e-12)

def _peak(a, b, R=9):
    bf = np.fft.fft2(b - b.mean())
    c = _plane(a, bf, _WC) + _plane(a, bf, _WG)
    S = c[N//2-R:N//2+R+1, N//2-R:N//2+R+1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    i = min(max(i, 1), 2*R-1); j = min(max(j, 1), 2*R-1)
    return j-R+_p3(S[i, j-1], S[i, j], S[i, j+1]), i-R+_p3(S[i-1, j], S[i, j], S[i+1, j])

def _pre(X):
    return X - nd.grey_opening(nd.gaussian_filter(X, 0.7), size=5)

def _lk(a, b, p, w0, stages=((1.0, 6), (0.0, 8))):
    for sg, its in stages:
        aa = nd.gaussian_filter(a, sg) if sg else a
        bb = nd.gaussian_filter(b, sg) if sg else b
        ay, ax = np.gradient(aa)
        for _ in range(its):
            U = p[0]+p[1]*_x+p[2]*_y; V = p[3]+p[4]*_x+p[5]*_y
            yy, xx = _Y+V, _X+U
            bw = nd.map_coordinates(bb, [yy, xx], order=3, mode='nearest')
            by, bx = np.gradient(bw)
            gx = 0.5*(ax+bx); gy = 0.5*(ay+by)
            r = bw - aa
            ins = (yy >= 0) & (yy <= N-1) & (xx >= 0) & (xx <= N-1)
            sc = np.sqrt((w0*r*r).sum()/w0.sum()) + 1e-9
            w = (w0*ins/(1+(r/(2*sc))**2)).ravel()
            J = np.stack([gx, gx*_x, gx*_y, gy, gy*_x, gy*_y], -1).reshape(-1, 6)
            H = J.T @ (J*w[:, None])
            H += np.eye(6)*(1e-3*np.trace(H) + 1e-12)
            dp = -np.linalg.solve(H, J.T @ (w*r.ravel()))
            dp[[0, 3]] = np.clip(dp[[0, 3]], -1, 1)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -.5, .5)
            p = p + dp
            if abs(dp[0]) + abs(dp[3]) < 1e-3:
                break
    return p

def estimate(A, B):
    a = _pre(np.asarray(A, float)); b = _pre(np.asarray(B, float))
    u0, v0 = _peak(a, b)
    p = _lk(a, b, np.array([u0, 0, 0, v0, 0, 0], float), _WL)
    if np.hypot(p[0]-u0, p[3]-v0) > 1.5:
        p = np.array([u0, 0, 0, v0, 0, 0], float)
    return float(p[0]), float(p[3])
