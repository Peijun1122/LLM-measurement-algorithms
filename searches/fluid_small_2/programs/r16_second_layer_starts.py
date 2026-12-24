import numpy as np
# idea: r12 with five shear starts for the affine model (du/dy = 0, +-0.2, +-0.45 px/px) instead of three, made faster (spline coefficients computed once per image, real FFTs, linear interpolation
# in the coarse multi-start Lucas-Kanade on the 1.2-px-smoothed images).
# 1. local contrast normalisation (high-pass 3 px, divide by local rms) removes static light envelopes and jet-edge glare.
# 2. layer choice: integer peak of forward + backward centre-weighted (sigma 8) correlation planes, +-10 px.
# 3. two motion models for the centre, both finished by iterative window-shifting correlation (forward + backward planes,
#    parabolic sub-pixel fit): (a) pure translation (sharp layers), (b) affine field from robust Lucas-Kanade, started with
#    du/dy = 0, +-0.2, +-0.45 (thin jet shear layers lie outside the basin of a pure-translation start); the start whose warp
#    best correlates with A at the centre is kept.
# 4. final window sigma 9 px in uniform flow, shrinking to 7 px when the affine gradient exceeds 0.08 px/px.
# 5. answer = blend of the two models weighted by (normalised centre correlation)^8: smooth model selection.
from scipy import ndimage as nd

N = 48; PAD = 12
Y, X = np.mgrid[:N, :N].astype(float)
x = (X-23.5)/10; y = (Y-23.5)/10; R2 = (X-23.5)**2 + (Y-23.5)**2
W8 = np.exp(-R2/(2*8.0**2)); W7 = np.exp(-R2/(2*7.0**2))
REL = 0.4
STARTS2 = ((2, 0.0), (2, 3.5), (2, -3.5))
STARTS = ((2, 0.0), (2, 2.0), (2, -2.0), (2, 4.5), (2, -4.5))

def _norm(I):
    h = I - nd.gaussian_filter(I, 3.0)
    s = np.sqrt(nd.gaussian_filter(h*h, 4.0))
    return h/(s + 0.25*np.sqrt((h*h).mean()) + 1e-9)

def _coef(b):
    return nd.spline_filter(np.pad(b, PAD, mode='edge'), 3, mode='nearest')

def _warp(cb, U, V):
    if cb.shape[0] == N:
        return nd.map_coordinates(cb, [Y+V, X+U], order=1, mode='nearest')
    return nd.map_coordinates(cb, [Y+V+PAD, X+U+PAD], order=3, mode='nearest', prefilter=False)

def _p3(l, m, r):
    d = l - 2*m + r
    return 0.0 if d >= 0 else float(np.clip(0.5*(l - r)/d, -0.5, 0.5))

def _xc(fa, b):
    return np.fft.fftshift(np.fft.irfft2(fa*np.fft.rfft2(b), s=(N, N)))

def _lk(a, cb, p, s, its):
    w0 = np.exp(-R2/(2*s*s)); ay, ax = np.gradient(a)
    for _ in range(its):
        U = p[0]+p[1]*x+p[2]*y; V = p[3]+p[4]*x+p[5]*y
        yy, xx = Y+V, X+U
        bw = _warp(cb, U, V)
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

def _citer(a0, cb0, p, W, its=4):
    p = p.copy(); faw = np.conj(np.fft.rfft2(a0*W)); Fa = np.fft.rfft2(a0)
    for it in range(its):
        U = p[0]+p[1]*x+p[2]*y; V = p[3]+p[4]*x+p[5]*y
        bw = _warp(cb0, U, V)
        c = _xc(faw, bw)[22:27, 22:27] + _xc(np.conj(np.fft.rfft2(bw*W)), a0)[22:27, 22:27][::-1, ::-1]
        i, j = np.unravel_index(np.argmax(c), c.shape); i = min(max(i, 1), 3); j = min(max(j, 1), 3)
        du = j-2+_p3(c[i, j-1], c[i, j], c[i, j+1]); dv = i-2+_p3(c[i-1, j], c[i, j], c[i+1, j])
        p[0] += du; p[3] += dv
        if abs(du)+abs(dv) < 1e-3: break
    q = 0.5*c[i, j]/np.sqrt((a0*a0*W).sum()*(bw*bw*W).sum() + 1e-12)
    return p, q

def estimate(A, B):
    A = np.asarray(A, float); B = np.asarray(B, float)
    a0 = _norm(A); b0 = _norm(B)
    R = 10
    fa0, fb0 = np.fft.rfft2(a0), np.fft.rfft2(b0)
    S = np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(a0*W8))*fb0, s=(N, N)))[24-R:25+R, 24-R:25+R] \
        + np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(b0*W8))*fa0, s=(N, N)))[24-R:25+R, 24-R:25+R][::-1, ::-1]
    i, j = np.unravel_index(np.argmax(S), S.shape); i = min(max(i, 1), 2*R-1); j = min(max(j, 1), 2*R-1)
    p0 = np.array([j-R+_p3(S[i, j-1], S[i, j], S[i, j+1]), 0, 0, i-R+_p3(S[i-1, j], S[i, j], S[i+1, j]), 0, 0])
    cb0 = _coef(b0)
    pk = (S == nd.maximum_filter(S, 3)) & (S >= REL*S.max()); pk[i-1:i+2, j-1:j+2] = False
    ii, jj = np.nonzero(pk); st = [(p0, gs) for gs in STARTS]
    if len(ii):
        k = np.argmax(S[ii, jj]); p1 = np.array([jj[k]-R, 0, 0, ii[k]-R, 0, 0], float)
        st += [(p1, gs) for gs in STARTS2]
    a1 = nd.gaussian_filter(a0, 1.2); cb1 = nd.gaussian_filter(b0, 1.2); best = None
    for pp, gs in st:
        q0 = pp.copy(); q0[gs[0]] = gs[1]
        q = _lk(a1, cb1, q0, 6.0, 6)
        bw = _warp(cb0, q[0]+q[1]*x+q[2]*y, q[3]+q[4]*x+q[5]*y)
        cst = -(W7*a0*bw).sum()/np.sqrt((W7*bw*bw).sum() + 1e-12)
        if best is None or cst < best[0]: best = (cst, q)
    p = best[1]
    p = _lk(nd.gaussian_filter(a0, 0.7), _coef(nd.gaussian_filter(b0, 0.7)), p, 7.0, 6)
    p = _lk(a0, cb0, p, 7.0, 5)
    g = np.abs(p[[1, 2, 4, 5]]).max()/10
    sw = 9.0 - 2.0*float(np.clip((g - 0.03)/0.05, 0, 1))
    Wf = np.exp(-R2/(2*sw*sw))
    pa, qa = _citer(a0, cb0, p, Wf)
    pt, qt = _citer(a0, cb0, p0, Wf)
    wa = max(qa, 1e-6)**8; wt = max(qt, 1e-6)**8
    out = (pa*wa + pt*wt)/(wa + wt)
    return float(out[0]), float(out[3])
