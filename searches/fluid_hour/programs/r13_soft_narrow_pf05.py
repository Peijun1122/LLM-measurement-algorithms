import numpy as np
# idea: two-member ensemble: the full r24 pipeline on linear top-hat images and on images with the brightest particles softly compressed (r26), answers averaged (linear images favour sparse jet-exit windows, compressed ones dense flows); r24 = as r23 with a sharper agreement scale (0.05 px instead of 0.2), so the wide support is used only where it really agrees; as r22 (top-hat, three starts, affine LK sigma 5.5, mode chosen by narrow+wide robust cost), then adaptive support: a wider LK (sigma 7.5) from the chosen mode is used when it agrees with the narrow one (uniform flow: less noise), the narrow one when they disagree (shear, gradients); robust affine Lucas-Kanade started from the three strongest correlation peaks;
# the answer is the converged solution with the lowest robust (Cauchy) matching cost on a common weighting, i.e. the global optimum of one objective instead of whichever peak happened to be highest
from scipy import ndimage as nd

N = 48
_Y, _X = np.mgrid[:N, :N].astype(float)
_x = (_X - 23.5)/10; _y = (_Y - 23.5)/10
_R2 = (_X - 23.5)**2 + (_Y - 23.5)**2

def _p3(l, m, r):
    d = l - 2*m + r
    return 0.0 if d >= 0 else float(np.clip(0.5*(l - r)/d, -0.5, 0.5))

def _cands(A, B, s=6.5, R=8, k=3):
    w = np.exp(-_R2/(2*s*s))
    a = (A - A.mean())*w; b = B - B.mean()
    c = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a))*np.fft.fft2(b)).real)
    S = c[N//2-R:N//2+R+1, N//2-R:N//2+R+1]
    pk = (S == nd.maximum_filter(S, size=3)) & (S > 0.5*S.max())
    pk[[0, -1], :] = False; pk[:, [0, -1]] = False
    ii, jj = np.nonzero(pk); o = np.argsort(-S[ii, jj])[:k]
    out = []
    for i, j in zip(ii[o], jj[o]):
        out.append((j-R+_p3(S[i, j-1], S[i, j], S[i, j+1]), i-R+_p3(S[i-1, j], S[i, j], S[i+1, j])))
    if not out:
        i, j = np.unravel_index(np.argmax(S), S.shape); out = [(float(j-R), float(i-R))]
    return out

def _pre(X):
    return X - nd.grey_opening(nd.gaussian_filter(X, 0.7), size=5)

def _clip(t):
    s = 0.5*np.percentile(t, 99) + 1e-6
    return s*np.arcsinh(t/s)

_ST = ((1.5, 6, 6.0), (0.8, 6, 5.5), (0.0, 6, 5.5))

def _lk(A, B, p, st=None):
    for sg, its, s in (st or _ST):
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

_W0 = np.exp(-_R2/(2*5.5**2))
TAU = 0.05
TS = 0.006
_W1 = np.exp(-_R2/(2*7.0**2))

def _cost(A, B, p, W):
    U = p[0]+p[1]*_x+p[2]*_y; V = p[3]+p[4]*_x+p[5]*_y
    bw = nd.map_coordinates(B, [_Y+V, _X+U], order=3, mode='nearest')
    r = bw - A
    sc = np.sqrt((W*(A*A)).sum()/W.sum()) + 1e-9
    return float((W*np.log1p((r/(2*sc))**2)).sum()/W.sum())

def _one(A, B):
    P, E = [], []
    for u0, v0 in _cands(A, B):
        p = _lk(A, B, np.array([u0, 0, 0, v0, 0, 0], float))
        P.append(p); E.append(_cost(A, B, p, _W0) + _cost(A, B, p, _W1))
    E = np.array(E); w = np.exp(-(E - E.min()) / TS); w /= w.sum()
    p = w @ np.array(P)
    q = _lk(A, B, p.copy(), ((0.0, 6, 6.5),))
    d = np.hypot(q[0]-p[0], q[3]-p[3])
    k = np.exp(-(d/TAU)**2)
    return np.array([k*q[0] + (1-k)*p[0], k*q[3] + (1-k)*p[3]])

def _estimate48(A, B):
    A = _pre(np.asarray(A, float)); B = _pre(np.asarray(B, float))
    r = 0.5*(_one(A, B) + _one(_clip(A), _clip(B)))
    return float(r[0]), float(r[1])


# r11 + light Gaussian prefilter sigma 0.5 after removing G (damps interpolation ringing; r10 used 0.8 and lost split); r09 + narrower supports of r07 (corr 6.5, cost 7, wide LK 6.5); r01 with a soft (Boltzmann, T=0.006) mix of the converged candidates instead of a hard argmin, so the answer varies continuously; G removed, then s1 pipeline (top-hat) on central 48x48
def estimate(A, B, G):
    A = nd.gaussian_filter(np.asarray(A, float) - G, 0.5); B = nd.gaussian_filter(np.asarray(B, float) - G, 0.5)
    return _estimate48(A[40:88, 40:88], B[40:88, 40:88])
