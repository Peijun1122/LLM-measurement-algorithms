import numpy as np
# r04 idea: start program s2 (layer choice, affine LK from several shear starts, window-shifting correlation, blend with translation) with the background G subtracted first and a smaller final correlation window (Gaussian sigma 7 -> 6 instead of 9 -> 7): less leak.
FIN = 'citer'; SW0 = 7.0; SW1 = 6.0; LKS = 7.0; BL = 1
# idea: r17 with a preference for the simplest start: the zero-shear start at the top peak keeps its place unless another
# start (shear or second layer) correlates at least 5% better at the centre - fewer spurious warps chosen by chance.
# r17 = r16 made faster (cached gradients, moment-matrix normal equations, bilinear coarse warp, 0.02 px coarse tolerance).
# 1. local contrast normalisation (high-pass 3 px, divide by local rms) removes static light envelopes and jet-edge glare.
# 2. layer choice: integer peak of forward + backward centre-weighted (sigma 8) correlation planes, +-10 px square.
# 3. two motion models for the centre, both finished by iterative window-shifting correlation (forward + backward planes,
#    parabolic sub-pixel fit): (a) pure translation from the top peak (sharp layers); (b) affine field from robust
#    Lucas-Kanade, started at the top peak with du/dy = 0, +-0.2, +-0.45 and, if a second peak exceeds 40% of the top, also
#    there with du/dy = 0, +-0.35 (thin jet shear layers and the other layer lie outside the basin of a single start);
#    the start whose warp best correlates with A at the centre is kept.
# 4. final window sigma 9 px in uniform flow, shrinking to 7 px when the affine gradient exceeds 0.08 px/px.
# 5. answer = blend of the two models weighted by (normalised centre correlation)^8: smooth model selection.
from scipy import ndimage as nd

N = 48; PAD = 12
Y, X = np.mgrid[:N, :N].astype(float)
x = (X-23.5)/10; y = (Y-23.5)/10; R2 = (X-23.5)**2 + (Y-23.5)**2
W8 = np.exp(-R2/(2*8.0**2)); W7 = np.exp(-R2/(2*7.0**2))
REL = 0.4
MARGIN = 0.05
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
        yy = np.clip(Y+V, 0, N-1.000001); xx = np.clip(X+U, 0, N-1.000001)
        i0 = yy.astype(int); j0 = xx.astype(int); fy = yy - i0; fx = xx - j0; f = cb.ravel(); k = i0*N + j0
        return (f[k]*(1-fx) + f[k+1]*fx)*(1-fy) + (f[k+N]*(1-fx) + f[k+N+1]*fx)*fy
    return nd.map_coordinates(cb, [Y+V+PAD, X+U+PAD], order=3, mode='nearest', prefilter=False)

def _p3(l, m, r):
    d = l - 2*m + r
    return 0.0 if d >= 0 else float(np.clip(0.5*(l - r)/d, -0.5, 0.5))

def _xc(fa, b):
    return np.fft.fftshift(np.fft.irfft2(fa*np.fft.rfft2(b), s=(N, N)))

P3 = np.stack([np.ones(N*N), x.ravel(), y.ravel()])
PP = (P3[:, None, :]*P3[None, :, :]).reshape(9, -1)

def _grad(I):
    gy = np.empty_like(I); gx = np.empty_like(I)
    gy[1:-1] = 0.5*(I[2:] - I[:-2]); gy[0] = I[1] - I[0]; gy[-1] = I[-1] - I[-2]
    gx[:, 1:-1] = 0.5*(I[:, 2:] - I[:, :-2]); gx[:, 0] = I[:, 1] - I[:, 0]; gx[:, -1] = I[:, -1] - I[:, -2]
    return gy, gx

def _lk(a, cb, p, s, its, ag=None, tol=1e-3):
    w0 = np.exp(-R2/(2*s*s)); ay, ax = ag if ag is not None else _grad(a); sw0 = w0.sum()
    for _ in range(its):
        U = p[0]+p[1]*x+p[2]*y; V = p[3]+p[4]*x+p[5]*y
        yy, xx = Y+V, X+U
        bw = _warp(cb, U, V)
        by, bx = _grad(bw)
        gx = 0.5*(ax+bx); gy = 0.5*(ay+by); r = bw - a
        ins = (yy >= 0) & (yy <= N-1) & (xx >= 0) & (xx <= N-1)
        sc = np.sqrt((w0*r*r).sum()/sw0) + 1e-9
        w = (w0*ins/(1+(r/(2*sc))**2)).ravel()
        gxr = gx.ravel(); gyr = gy.ravel(); wgx = w*gxr; wgy = w*gyr
        M = PP @ np.stack([wgx*gxr, wgx*gyr, wgy*gyr], 1)
        Hxx = M[:, 0].reshape(3, 3); Hxy = M[:, 1].reshape(3, 3); Hyy = M[:, 2].reshape(3, 3)
        H = np.block([[Hxx, Hxy], [Hxy, Hyy]]); H += np.eye(6)*(1e-4*np.trace(H) + 1e-12)
        rr = r.ravel(); g = (P3 @ np.stack([wgx*rr, wgy*rr], 1)).T.ravel()
        dp = -np.linalg.solve(H, g)
        dp[[0, 3]] = np.clip(dp[[0, 3]], -1, 1); dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -.5, .5)
        p = p + dp
        if abs(dp[0]) + abs(dp[3]) < tol: break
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

def _estimate48(A, B):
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
    a1 = nd.gaussian_filter(a0, 1.2); cb1 = nd.gaussian_filter(b0, 1.2); best = None; g1 = _grad(a1)
    for pp, gs in st:
        q0 = pp.copy(); q0[gs[0]] = gs[1]
        q = _lk(a1, cb1, q0, 6.0, 6, g1, 0.02)
        bw = _warp(cb0, q[0]+q[1]*x+q[2]*y, q[3]+q[4]*x+q[5]*y)
        cst = -(W7*a0*bw).sum()/np.sqrt((W7*bw*bw).sum() + 1e-12)
        if pp is p0 and gs[1] == 0.0: cst *= 1.0 + MARGIN
        if best is None or cst < best[0]: best = (cst, q)
    p = best[1]
    p = _lk(nd.gaussian_filter(a0, 0.7), _coef(nd.gaussian_filter(b0, 0.7)), p, 7.0, 6)
    p = _lk(a0, cb0, p, LKS, 5)
    if FIN == 'lk': return float(p[0]), float(p[3])
    g = np.abs(p[[1, 2, 4, 5]]).max()/10
    sw = SW0 - (SW0 - SW1)*float(np.clip((g - 0.03)/0.05, 0, 1))
    Wf = np.exp(-R2/(2*sw*sw))
    pa, qa = _citer(a0, cb0, p, Wf)
    pt, qt = _citer(a0, cb0, p0, Wf)
    wa = max(qa, 1e-6)**8; wt = max(qt, 1e-6)**8
    out = (pa*wa + pt*wt)/(wa + wt) if BL else pa
    return float(out[0]), float(out[3])


# reads only the central 48x48 pixels and not the background
def estimate(A, B, G):
    A = A - G; B = B - G; return _estimate48(A[40:88, 40:88], B[40:88, 40:88])
