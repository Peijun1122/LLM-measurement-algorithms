import numpy as np
from scipy import ndimage as nd
# r12 idea: r11 rewritten without the dead experimental branches (same computation).
# 1. background G subtracted; local contrast normalisation (high-pass 3 px, divide by local rms + floor) on the whole window.
# 2. layer choice: forward + backward centre-weighted (sigma 8) correlation planes of the central 48x48, +-10 px; top peak p0,
#    second peak p1 if it exceeds 40% of the top.
# 3. eleven affine starts at p0 (du/dy 0, +-2, +-3.5, +-5 and dv/dx +-2, +-4 in px per 10 px) and three at p1 (du/dy 0, +-3.5)
#    refined together by one batched robust Lucas-Kanade (smoothed images, bilinear warp); ranked by centre correlation
#    (5% bonus for the plain start at p0).
# 4. the two best distinct starts are fully refined (LK on 0.7-smoothed images, then on the images, cubic warp with real
#    border pixels of B) and finished by window-shifting correlation (Gaussian window 7 px, 6 px in strong gradients) in which
#    pixels that still do not match after the warp are down-weighted (Cauchy on the smoothed squared residual).
# 5. answer = blend of the two refined candidates and the translation-only path from p0, weights (normalised correlation)^8.
N = 48; PAD = 12; CC = (N - 1)/2; H2 = N//2
Y, X = np.mgrid[:N, :N].astype(float)
x = (X - CC)/10; y = (Y - CC)/10; R2 = (X - CC)**2 + (Y - CC)**2
W8 = np.exp(-R2/(2*8.0**2)); W7 = np.exp(-R2/(2*7.0**2))
REL = 0.4; MARGIN = 0.05; ROB = 8.0
STARTS = ((2, 0.0), (2, 2.0), (2, -2.0), (2, 3.5), (2, -3.5), (2, 5.0), (2, -5.0), (4, 2.0), (4, -2.0), (4, 4.0), (4, -4.0))
STARTS2 = ((2, 0.0), (2, 3.5), (2, -3.5))
P3 = np.stack([np.ones(N*N), x.ravel(), y.ravel()])
PP = (P3[:, None, :]*P3[None, :, :]).reshape(9, -1)

def _norm(I):
    h = I - nd.gaussian_filter(I, 3.0)
    s = np.sqrt(nd.gaussian_filter(h*h, 4.0))
    return h/(s + 0.25*np.sqrt((h*h).mean()) + 1e-9)

def _coef(b):
    if b.shape[0] == N + 2*PAD: return nd.spline_filter(b, 3, mode='nearest')
    return nd.spline_filter(np.pad(b, PAD, mode='edge'), 3, mode='nearest')

def _warp(cb, U, V):
    if cb.shape[0] == N:
        yy = np.clip(Y + V, 0, N - 1.000001); xx = np.clip(X + U, 0, N - 1.000001)
        i0 = yy.astype(int); j0 = xx.astype(int); fy = yy - i0; fx = xx - j0; f = cb.ravel(); k = i0*N + j0
        return (f[k]*(1 - fx) + f[k + 1]*fx)*(1 - fy) + (f[k + N]*(1 - fx) + f[k + N + 1]*fx)*fy
    return nd.map_coordinates(cb, [Y + V + PAD, X + U + PAD], order=3, mode='nearest', prefilter=False)

def _p3(l, m, r):
    d = l - 2*m + r
    return 0.0 if d >= 0 else float(np.clip(0.5*(l - r)/d, -0.5, 0.5))

def _xc(fa, b):
    return np.fft.fftshift(np.fft.irfft2(fa*np.fft.rfft2(b), s=(N, N)))

def _grad(I):
    gy = np.empty_like(I); gx = np.empty_like(I)
    gy[1:-1] = 0.5*(I[2:] - I[:-2]); gy[0] = I[1] - I[0]; gy[-1] = I[-1] - I[-2]
    gx[:, 1:-1] = 0.5*(I[:, 2:] - I[:, :-2]); gx[:, 0] = I[:, 1] - I[:, 0]; gx[:, -1] = I[:, -1] - I[:, -2]
    return gy, gx

def _lk(a, cb, p, s, its, ag, tol=1e-3):
    w0 = np.exp(-R2/(2*s*s)); ay, ax = ag; sw0 = w0.sum()
    for _ in range(its):
        U = p[0] + p[1]*x + p[2]*y; V = p[3] + p[4]*x + p[5]*y
        yy, xx = Y + V, X + U
        bw = _warp(cb, U, V)
        by, bx = _grad(bw)
        gx = 0.5*(ax + bx); gy = 0.5*(ay + by); r = bw - a
        ins = (yy >= 0) & (yy <= N - 1) & (xx >= 0) & (xx <= N - 1)
        sc = np.sqrt((w0*r*r).sum()/sw0) + 1e-9
        w = (w0*ins/(1 + (r/(2*sc))**2)).ravel()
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

def _lkb(a, cb, P, s, its, ag):
    # all starts at once (bilinear warp), same update as _lk
    w0 = np.exp(-R2/(2*s*s)).ravel(); ay, ax = ag; ax = ax.ravel(); ay = ay.ravel(); af = a.ravel(); sw0 = w0.sum()
    xr = x.ravel(); yr = y.ravel(); Xr = X.ravel(); Yr = Y.ravel(); f = cb.ravel(); P = P.copy(); K = len(P)
    for _ in range(its):
        U = P[:, :1] + P[:, 1:2]*xr + P[:, 2:3]*yr; V = P[:, 3:4] + P[:, 4:5]*xr + P[:, 5:6]*yr
        yy = Yr + V; xx = Xr + U; ins = (yy >= 0) & (yy <= N - 1) & (xx >= 0) & (xx <= N - 1)
        yc = np.clip(yy, 0, N - 1.000001); xc = np.clip(xx, 0, N - 1.000001); i0 = yc.astype(int); j0 = xc.astype(int)
        fy = yc - i0; fx = xc - j0; k = i0*N + j0
        bw = ((f[k]*(1 - fx) + f[k + 1]*fx)*(1 - fy) + (f[k + N]*(1 - fx) + f[k + N + 1]*fx)*fy).reshape(K, N, N)
        by = np.empty_like(bw); bx = np.empty_like(bw)
        by[:, 1:-1] = 0.5*(bw[:, 2:] - bw[:, :-2]); by[:, 0] = bw[:, 1] - bw[:, 0]; by[:, -1] = bw[:, -1] - bw[:, -2]
        bx[:, :, 1:-1] = 0.5*(bw[:, :, 2:] - bw[:, :, :-2]); bx[:, :, 0] = bw[:, :, 1] - bw[:, :, 0]; bx[:, :, -1] = bw[:, :, -1] - bw[:, :, -2]
        bw = bw.reshape(K, -1); gx = 0.5*(ax + bx.reshape(K, -1)); gy = 0.5*(ay + by.reshape(K, -1)); r = bw - af
        sc = np.sqrt((w0*r*r).sum(1, keepdims=True)/sw0) + 1e-9; w = w0*ins/(1 + (r/(2*sc))**2)
        wgx = w*gx; wgy = w*gy
        M = (np.stack([wgx*gx, wgx*gy, wgy*gy], 1) @ PP.T).reshape(K, 3, 3, 3); H = np.empty((K, 6, 6))
        H[:, :3, :3] = M[:, 0]; H[:, :3, 3:] = M[:, 1]; H[:, 3:, :3] = M[:, 1]; H[:, 3:, 3:] = M[:, 2]
        tr = np.trace(H, axis1=1, axis2=2); H += np.eye(6)[None]*(1e-4*tr + 1e-12)[:, None, None]
        g = (np.stack([wgx*r, wgy*r], 1) @ P3.T).reshape(K, 6)
        dp = -np.linalg.solve(H, g[..., None])[..., 0]
        dp[:, [0, 3]] = np.clip(dp[:, [0, 3]], -1, 1); dp[:, [1, 2, 4, 5]] = np.clip(dp[:, [1, 2, 4, 5]], -.5, .5)
        P = P + dp
    return P

def _citer(a0, cb0, p, W, its=4):
    # window-shifting correlation; robust pixel weights from the residual after the first warp
    p = p.copy()
    for it in range(its):
        U = p[0] + p[1]*x + p[2]*y; V = p[3] + p[4]*x + p[5]*y
        bw = _warp(cb0, U, V)
        if it == 0:
            e = nd.gaussian_filter((bw - a0)**2, 1.5); Wm = W/(1.0 + e/(ROB*np.median(e) + 1e-12))
            faw = np.conj(np.fft.rfft2(a0*Wm))
        c = _xc(faw, bw)[H2 - 2:H2 + 3, H2 - 2:H2 + 3] + _xc(np.conj(np.fft.rfft2(bw*Wm)), a0)[H2 - 2:H2 + 3, H2 - 2:H2 + 3][::-1, ::-1]
        i, j = np.unravel_index(np.argmax(c), c.shape); i = min(max(i, 1), 3); j = min(max(j, 1), 3)
        du = j - 2 + _p3(c[i, j - 1], c[i, j], c[i, j + 1]); dv = i - 2 + _p3(c[i - 1, j], c[i, j], c[i + 1, j])
        p[0] += du; p[3] += dv
        if abs(du) + abs(dv) < 1e-3: break
    q = 0.5*c[i, j]/np.sqrt((a0*a0*W).sum()*(bw*bw*W).sum() + 1e-12)
    return p, q

def _estimate48(a0, b0, bpad):
    R = 10
    fa0, fb0 = np.fft.rfft2(a0), np.fft.rfft2(b0)
    S = np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(a0*W8))*fb0, s=(N, N)))[H2 - R:H2 + 1 + R, H2 - R:H2 + 1 + R] \
        + np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(b0*W8))*fa0, s=(N, N)))[H2 - R:H2 + 1 + R, H2 - R:H2 + 1 + R][::-1, ::-1]
    i, j = np.unravel_index(np.argmax(S), S.shape); i = min(max(i, 1), 2*R - 1); j = min(max(j, 1), 2*R - 1)
    p0 = np.array([j - R + _p3(S[i, j - 1], S[i, j], S[i, j + 1]), 0, 0, i - R + _p3(S[i - 1, j], S[i, j], S[i + 1, j]), 0, 0])
    cb0 = _coef(bpad)
    pk = (S == nd.maximum_filter(S, 3)) & (S >= REL*S.max()); pk[i - 1:i + 2, j - 1:j + 2] = False
    ii, jj = np.nonzero(pk); st = [(p0, gs) for gs in STARTS]
    if len(ii):
        k = np.argmax(S[ii, jj]); p1 = np.array([jj[k] - R, 0, 0, ii[k] - R, 0, 0], float)
        st += [(p1, gs) for gs in STARTS2]
    a1 = nd.gaussian_filter(a0, 1.2); cb1 = nd.gaussian_filter(b0, 1.2); g1 = _grad(a1)
    Q0 = []
    for pp, gs in st:
        q0 = pp.copy(); q0[gs[0]] = gs[1]; Q0.append(q0)
    QB = _lkb(a1, cb1, np.array(Q0), 6.0, 4, g1)
    allr = []
    for kk, (pp, gs) in enumerate(st):
        q = QB[kk]
        bw = _warp(cb0, q[0] + q[1]*x + q[2]*y, q[3] + q[4]*x + q[5]*y)
        cst = -(W7*a0*bw).sum()/np.sqrt((W7*bw*bw).sum() + 1e-12)
        if pp is p0 and gs[1] == 0.0: cst *= 1.0 + MARGIN
        allr.append((cst, q))
    allr.sort(key=lambda t: t[0]); sel = []
    for cst, q in allr:
        if all(np.hypot(q[0] - r[0], q[3] - r[3]) > 0.5 or np.abs(q[[1, 2, 4, 5]] - r[[1, 2, 4, 5]]).max() > 1.0 for r in sel): sel.append(q)
        if len(sel) == 2: break
    a07 = nd.gaussian_filter(a0, 0.7); cb07 = _coef(nd.gaussian_filter(b0, 0.7)); ag07 = _grad(a07); ag0 = _grad(a0)
    cand = []; best = None
    for q in sel:
        pq = _lk(a07, cb07, q, 7.0, 4, ag07, 0.005)
        pq = _lk(a0, cb0, pq, 7.0, 4, ag0)
        g = np.abs(pq[[1, 2, 4, 5]]).max()/10
        sw = 7.0 - 1.0*float(np.clip((g - 0.03)/0.05, 0, 1))
        Wf = np.exp(-R2/(2*sw*sw))
        pa, qa = _citer(a0, cb0, pq, Wf)
        cand.append((qa, pa))
        if best is None or qa > best[0]: best = (qa, Wf)
    pt, qt = _citer(a0, cb0, p0, best[1]); cand.append((qt, pt))
    ww = np.array([max(c[0], 1e-6)**8 for c in cand])
    out = sum(w_*c[1] for w_, c in zip(ww, cand))/ww.sum()
    return float(out[0]), float(out[3])

def estimate(A, B, G):
    A = A - G; B = B - G; o = 64 - N//2
    a = _norm(A); b = _norm(B)
    return _estimate48(a[o:o + N, o:o + N], b[o:o + N, o:o + N], b[o - PAD:o + N + PAD, o - PAD:o + N + PAD])
