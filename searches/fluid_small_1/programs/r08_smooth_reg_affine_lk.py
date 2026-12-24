import numpy as np
# idea: top-hat background removal; init and final LK stage on images smoothed with sigma 1 (insensitive to blur, fewer mode flips); affine gradients weakly regularised towards zero; centre-weighted affine Lucas-Kanade registration (intensity-gradient least squares, robust IRLS, coarse-to-fine), value of the affine field at the centre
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

def estimate(A, B):
    A = np.asarray(A, float); B = np.asarray(B, float)
    A = A - nd.grey_opening(nd.gaussian_filter(A, 0.7), size=5); B = B - nd.grey_opening(nd.gaussian_filter(B, 0.7), size=5)
    n, m = A.shape
    Y, X = np.mgrid[:n, :m].astype(float)
    x = (X-(m-1)/2)/10; y = (Y-(n-1)/2)/10
    r2 = (x*x + y*y)*100
    u0, v0 = _init(nd.gaussian_filter(A, 1.0), nd.gaussian_filter(B, 1.0))
    p = np.array([u0, 0, 0, v0, 0, 0], float)
    for sg, its, s in ((1.5, 6, 6.0), (1.0, 10, 7.0)):
        a = nd.gaussian_filter(A, sg) if sg else A
        b = nd.gaussian_filter(B, sg) if sg else B
        w0 = np.exp(-r2/(2*s*s))
        ay, ax = np.gradient(a)
        for _ in range(its):
            U = p[0]+p[1]*x+p[2]*y; V = p[3]+p[4]*x+p[5]*y
            yy, xx = Y+V, X+U
            bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
            by, bx = np.gradient(bw)
            gx = 0.5*(ax+bx); gy = 0.5*(ay+by)
            r = bw - a
            ins = (yy >= 0) & (yy <= n-1) & (xx >= 0) & (xx <= m-1)
            sc = np.sqrt((w0*r*r).sum()/w0.sum()) + 1e-9
            w = (w0*ins/(1+(r/(2*sc))**2)).ravel()
            J = np.stack([gx, gx*x, gx*y, gy, gy*x, gy*y], -1).reshape(-1, 6)
            H = J.T @ (J*w[:, None])
            H += np.eye(6)*(1e-4*np.trace(H) + 1e-12) + np.diag([0, 1, 1, 0, 1, 1])*0.05*(H[0, 0] + H[3, 3])
            dp_reg = True
            gr = J.T @ (w*r.ravel()); gr = gr + np.array([0, p[1], p[2], 0, p[4], p[5]])*0.05*(H[0, 0] + H[3, 3])
            dp = -np.linalg.solve(H, gr)
            dp[[0, 3]] = np.clip(dp[[0, 3]], -1, 1)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -.5, .5)
            p += dp
            if abs(dp[0]) + abs(dp[3]) < 1e-3:
                break
    return float(p[0]), float(p[3])
