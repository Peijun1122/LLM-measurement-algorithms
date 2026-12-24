import numpy as np
# idea: r11 plus multi-start shear for the affine model: thin jet-exit shear layers (du/dy ~0.4 px/px) are outside the
# basin of Lucas-Kanade started from pure translation, so LK is started with du/dy = 0, +0.35, -0.35 at the coarse level and the
# start whose warp gives the highest normalised centre correlation is kept.
# r11: adaptive final window: the affine LK gradient measures how uniform the flow is around the centre;
# sigma of the centre correlation goes continuously from 9 px (uniform flow, gradient < 0.03 px/px) to 7 px (gradient > 0.08),
# more particles where the surroundings move like the centre, less reach where they do not.
# r10: r09 plus symmetric final correlation: the sigma-7 centre correlation in each refinement step also sums the forward
# and backward planes (window on A vs warped B, window on warped B vs A). Base idea as r07 (blend of translation and affine-deformation models, sigma-7 centre correlation) but the layer is chosen
# from the sum of the forward (window on A) and backward (window on B) correlation planes: twice the particle evidence.
# r07: Two motion models for the centre window, both finished by iterative window-shifting correlation (sigma 6):
# (1) pure translation from the wide correlation peak (best at sharp jet-edge shear layers),
# (2) affine deformation from robust Lucas-Kanade (best in smooth vortical flow).
# Each model's normalised correlation peak at convergence measures how well it explains the centre;
# the answer is their average weighted by (peak)^8, a smooth model selection.
from scipy import ndimage as nd

N = 48
STARTS = (0.0, 3.5, -3.5); GI = 2
Y, X = np.mgrid[:N, :N].astype(float)
x = (X-23.5)/10; y = (Y-23.5)/10; R2 = (X-23.5)**2 + (Y-23.5)**2
W6 = np.exp(-R2/(2*7.0**2)); W8 = np.exp(-R2/(2*8.0**2))

def _norm(I):
    h = I - nd.gaussian_filter(I, 3.0)
    s = np.sqrt(nd.gaussian_filter(h*h, 4.0))
    return h/(s + 0.25*np.sqrt((h*h).mean()) + 1e-9)

def _p3(l, m, r):
    d = l - 2*m + r
    return 0.0 if d >= 0 else float(np.clip(0.5*(l - r)/d, -0.5, 0.5))

def _corr(a, b, w):
    return np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a*w))*np.fft.fft2(b)).real)

def _lk(a, b, p, s, its, ret=False):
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
    if ret:
        U = p[0]+p[1]*x+p[2]*y; V = p[3]+p[4]*x+p[5]*y
        bw = nd.map_coordinates(b, [Y+V, X+U], order=3, mode='nearest'); r = bw - a
        return p, (w0*np.log1p((r/(2*sc))**2)).sum()
    return p

def _citer(a0, b0, p, W6, its=4):
    p = p.copy()
    for it in range(its):
        U = p[0]+p[1]*x+p[2]*y; V = p[3]+p[4]*x+p[5]*y
        bw = nd.map_coordinates(b0, [Y+V, X+U], order=3, mode='nearest')
        c = _corr(a0, bw, W6)[22:27, 22:27] + _corr(bw, a0, W6)[22:27, 22:27][::-1, ::-1]
        i, j = np.unravel_index(np.argmax(c), c.shape); i = min(max(i, 1), 3); j = min(max(j, 1), 3)
        du = j-2+_p3(c[i, j-1], c[i, j], c[i, j+1]); dv = i-2+_p3(c[i-1, j], c[i, j], c[i+1, j])
        p[0] += du; p[3] += dv
        if abs(du)+abs(dv) < 1e-3: break
    q = 0.5*c[i, j]/np.sqrt((a0*a0*W6).sum()*(bw*bw*W6).sum() + 1e-12)
    return p, q

def estimate(A, B):
    A = np.asarray(A, float); B = np.asarray(B, float)
    a0 = _norm(A); b0 = _norm(B)
    R = 10
    S = _corr(a0, b0, W8)[24-R:25+R, 24-R:25+R] + _corr(b0, a0, W8)[24-R:25+R, 24-R:25+R][::-1, ::-1]
    i, j = np.unravel_index(np.argmax(S), S.shape); i = min(max(i, 1), 2*R-1); j = min(max(j, 1), 2*R-1)
    p0 = np.array([j-R+_p3(S[i, j-1], S[i, j], S[i, j+1]), 0, 0, i-R+_p3(S[i-1, j], S[i, j], S[i+1, j]), 0, 0])
    a1 = nd.gaussian_filter(a0, 1.2); b1 = nd.gaussian_filter(b0, 1.2); best = None
    for gs in STARTS:
        q0 = p0.copy(); q0[GI] = gs
        q = _lk(a1, b1, q0, 6.0, 6)
        U = q[0]+q[1]*x+q[2]*y; V = q[3]+q[4]*x+q[5]*y
        bw = nd.map_coordinates(b0, [Y+V, X+U], order=3, mode='nearest')
        cst = -(W6*a0*bw).sum()/np.sqrt((W6*bw*bw).sum() + 1e-12)
        if best is None or cst < best[0]: best = (cst, q)
    p = best[1]
    for sg, its, s in ((0.7, 6, 7.0), (0.0, 5, 7.0)):
        a = nd.gaussian_filter(a0, sg) if sg else a0; b = nd.gaussian_filter(b0, sg) if sg else b0
        p = _lk(a, b, p, s, its)
    g = np.abs(p[[1, 2, 4, 5]]).max()/10
    sw = 9.0 - 2.0*float(np.clip((g - 0.03)/0.05, 0, 1))
    Wf = np.exp(-R2/(2*sw*sw))
    pa, qa = _citer(a0, b0, p, Wf)
    pt, qt = _citer(a0, b0, p0, Wf)
    wa = max(qa, 1e-6)**8; wt = max(qt, 1e-6)**8
    out = (pa*wa + pt*wt)/(wa + wt)
    return float(out[0]), float(out[3])
