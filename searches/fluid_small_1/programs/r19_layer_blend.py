import numpy as np
# idea: motion layers with soft ownership. Top-hat background removal; affine LK modes started from the strongest correlation peaks;
# every pixel is softly assigned to the modes by its local matching error; the answer is the mean of the modes' centre values weighted by
# how much of the textured centre neighbourhood each mode owns. Shear-layer windows give a stable area-weighted blend instead of flipping.
from scipy import ndimage as nd

N = 48
_Y, _X = np.mgrid[:N, :N].astype(float)
_x = (_X - 23.5)/10; _y = (_Y - 23.5)/10
_R2 = (_X - 23.5)**2 + (_Y - 23.5)**2
_WC = np.exp(-_R2/(2*5.5**2))
TAU = 0.15

def _p3(l, m, r):
    d = l - 2*m + r
    return 0.0 if d >= 0 else float(np.clip(0.5*(l - r)/d, -0.5, 0.5))

def _cands(A, B, s=8.0, R=9, k=3):
    w = np.exp(-_R2/(2*s*s))
    a = (A - A.mean())*w; b = B - B.mean()
    c = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a))*np.fft.fft2(b)).real)
    S = c[N//2-R:N//2+R+1, N//2-R:N//2+R+1]
    pk = (S == nd.maximum_filter(S, size=3)) & (S > 0.4*S.max())
    pk[[0, -1], :] = False; pk[:, [0, -1]] = False
    ii, jj = np.nonzero(pk); o = np.argsort(-S[ii, jj])[:k]
    out = [(j-R+_p3(S[i, j-1], S[i, j], S[i, j+1]), i-R+_p3(S[i-1, j], S[i, j], S[i+1, j])) for i, j in zip(ii[o], jj[o])]
    if not out:
        i, j = np.unravel_index(np.argmax(S), S.shape); out = [(float(j-R), float(i-R))]
    return out

def _pre(X):
    return X - nd.grey_opening(nd.gaussian_filter(X, 0.7), size=5)

_ST = ((1.5, 6, 6.0), (0.8, 6, 5.5), (0.0, 6, 5.5))

def _lk(A, B, p):
    for sg, its, s in _ST:
        a = nd.gaussian_filter(A, sg) if sg else A
        b = nd.gaussian_filter(B, sg) if sg else B
        w0 = np.exp(-_R2/(2*s*s))
        ay, ax = np.gradient(a)
        for _ in range(its):
            U = p[0]+p[1]*_x+p[2]*_y; V = p[3]+p[4]*_x+p[5]*_y
            yy, xx = _Y+V, _X+U
            bw = nd.map_coordinates(b, [yy, xx], order=3, mode='nearest')
            by, bx = np.gradient(bw)
            gx = 0.5*(ax+bx); gy = 0.5*(ay+by)
            r = bw - a
            ins = (yy >= 0) & (yy <= N-1) & (xx >= 0) & (xx <= N-1)
            sc = np.sqrt((w0*r*r).sum()/w0.sum()) + 1e-9
            w = (w0*ins/(1+(r/(2*sc))**2)).ravel()
            J = np.stack([gx, gx*_x, gx*_y, gy, gy*_x, gy*_y], -1).reshape(-1, 6)
            H = J.T @ (J*w[:, None])
            H += np.eye(6)*(1e-4*np.trace(H) + 1e-12)
            dp = -np.linalg.solve(H, J.T @ (w*r.ravel()))
            dp[[0, 3]] = np.clip(dp[[0, 3]], -1, 1)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -.5, .5)
            p = p + dp
            if abs(dp[0]) + abs(dp[3]) < 1e-3:
                break
    return p

def estimate(A, B):
    A = _pre(np.asarray(A, float)); B = _pre(np.asarray(B, float))
    modes = []
    for u0, v0 in _cands(A, B):
        p = _lk(A, B, np.array([u0, 0, 0, v0, 0, 0], float))
        if all(np.hypot(p[0]-q[0], p[3]-q[3]) > 0.5 for q in modes):
            modes.append(p)
    if len(modes) == 1:
        return float(modes[0][0]), float(modes[0][3])
    a = nd.gaussian_filter(A, 0.8); b = nd.gaussian_filter(B, 0.8)
    den = nd.gaussian_filter(a*a, 2.0)
    E = []
    for p in modes:
        U = p[0]+p[1]*_x+p[2]*_y; V = p[3]+p[4]*_x+p[5]*_y
        bw = nd.map_coordinates(b, [_Y+V, _X+U], order=1, mode='nearest')
        E.append(nd.gaussian_filter((bw - a)**2, 2.0)/(den + nd.gaussian_filter(bw*bw, 2.0) + 1e-9))
    E = np.array(E)
    P = np.exp(-(E - E.min(0))/TAU); P /= P.sum(0)
    T = _WC*den
    Wk = (P*T).sum((1, 2)); Wk /= Wk.sum()
    u = sum(w*p[0] for w, p in zip(Wk, modes)); v = sum(w*p[3] for w, p in zip(Wk, modes))
    return float(u), float(v)
