# r10 idea: r09, and the final window-shifting correlation down-weights pixels that do not match after the warp (Cauchy weight on the locally smoothed squared residual, scale 8x its median): unmatched particles (out-of-plane loss, edges) no longer pull the peak.
import numpy as np
# r04 idea: start program s2 (layer choice, affine LK from several shear starts, window-shifting correlation, blend with translation) with the background G subtracted first and a smaller final correlation window (Gaussian sigma 7 -> 6 instead of 9 -> 7): less leak.
FIN = 'citer'; SW0 = float('7'); SW1 = float('6'); LKS = 7.0; BL = 1
WIDE = [float(v) for v in ''.split(',') if v]; GAMI = float('2.5'); NORMFULL = int('1')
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

N = int('48'); PAD = 12; CC = (N-1)/2; H2 = N//2
Y, X = np.mgrid[:N, :N].astype(float)
x = (X-CC)/10; y = (Y-CC)/10; R2 = (X-CC)**2 + (Y-CC)**2
W8 = np.exp(-R2/(2*8.0**2)); W7 = np.exp(-R2/(2*7.0**2))
REL = 0.4
MARGIN = 0.05
STARTS2 = ((2, 0.0), (2, 3.5), (2, -3.5)) + (((4, 3.5), (4, -3.5)) if int('0') else ())
STARTS = ((2, 0.0), (2, 2.0), (2, -2.0), (2, 4.5), (2, -4.5)) + (((4, 2.0), (4, -2.0), (4, 4.5), (4, -4.5)) if int('4') == 1 else ())
if int('4') == 2: STARTS = ((2, 0.0), (2, 3.0), (2, -3.0), (4, 3.0), (4, -3.0))
if int('4') == 3: STARTS = ((2, 0.0), (2, 2.5), (2, -2.5), (2, 5.0), (2, -5.0), (4, 3.0), (4, -3.0))
if int('4') == 4: STARTS = ((2, 0.0), (2, 2.0), (2, -2.0), (2, 3.5), (2, -3.5), (2, 5.0), (2, -5.0), (4, 2.0), (4, -2.0), (4, 4.0), (4, -4.0))
if int('4') == 5: STARTS = ((2, 0.0), (2, 2.5), (2, -2.5), (2, 5.0), (2, -5.0), (4, 2.5), (4, -2.5), (4, 5.0), (4, -5.0))

NHP = float('3'); NEN = float('4'); NFL = float('0.25')
def _norm(I, extra=None):
    h = I - nd.gaussian_filter(I, NHP)
    s = np.sqrt(nd.gaussian_filter(h*h, NEN))
    den = s + NFL*np.sqrt((h*h).mean()) + 1e-9
    if extra is not None: return h/den, (extra - nd.gaussian_filter(extra, 3.0))/den
    return h/den
GW = float('0'); GWS = float('3')
WMAP = [None]

def _coef(b):
    if b.shape[0] == N + 2*PAD: return nd.spline_filter(b, 3, mode='nearest')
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

def _lkb(a, cb, P, s, its, ag):
    w0 = np.exp(-R2/(2*s*s)).ravel(); ay, ax = ag; ax = ax.ravel(); ay = ay.ravel(); af = a.ravel(); sw0 = w0.sum()
    xr = x.ravel(); yr = y.ravel(); Xr = X.ravel(); Yr = Y.ravel(); f = cb.ravel(); P = P.copy(); K = len(P)
    for _ in range(its):
        U = P[:, :1] + P[:, 1:2]*xr + P[:, 2:3]*yr; V = P[:, 3:4] + P[:, 4:5]*xr + P[:, 5:6]*yr
        yy = Yr + V; xx = Xr + U; ins = (yy >= 0) & (yy <= N-1) & (xx >= 0) & (xx <= N-1)
        yc = np.clip(yy, 0, N-1.000001); xc = np.clip(xx, 0, N-1.000001); i0 = yc.astype(int); j0 = xc.astype(int); fy = yc - i0; fx = xc - j0; k = i0*N + j0
        bw = ((f[k]*(1-fx) + f[k+1]*fx)*(1-fy) + (f[k+N]*(1-fx) + f[k+N+1]*fx)*fy).reshape(K, N, N)
        by = np.empty_like(bw); bx = np.empty_like(bw)
        by[:, 1:-1] = 0.5*(bw[:, 2:] - bw[:, :-2]); by[:, 0] = bw[:, 1] - bw[:, 0]; by[:, -1] = bw[:, -1] - bw[:, -2]
        bx[:, :, 1:-1] = 0.5*(bw[:, :, 2:] - bw[:, :, :-2]); bx[:, :, 0] = bw[:, :, 1] - bw[:, :, 0]; bx[:, :, -1] = bw[:, :, -1] - bw[:, :, -2]
        bw = bw.reshape(K, -1); gx = 0.5*(ax + bx.reshape(K, -1)); gy = 0.5*(ay + by.reshape(K, -1)); r = bw - af
        sc = np.sqrt((w0*r*r).sum(1, keepdims=True)/sw0) + 1e-9; w = w0*ins/(1 + (r/(2*sc))**2)
        wgx = w*gx; wgy = w*gy
        M = np.stack([wgx*gx, wgx*gy, wgy*gy], 1) @ PP.T
        M = M.reshape(K, 3, 3, 3); H = np.empty((K, 6, 6))
        H[:, :3, :3] = M[:, 0]; H[:, :3, 3:] = M[:, 1]; H[:, 3:, :3] = M[:, 1]; H[:, 3:, 3:] = M[:, 2]
        tr = np.trace(H, axis1=1, axis2=2); H += np.eye(6)[None]*(1e-4*tr + 1e-12)[:, None, None]
        g = (np.stack([wgx*r, wgy*r], 1) @ P3.T).reshape(K, 6)
        dp = -np.linalg.solve(H, g[..., None])[..., 0]
        dp[:, [0, 3]] = np.clip(dp[:, [0, 3]], -1, 1); dp[:, [1, 2, 4, 5]] = np.clip(dp[:, [1, 2, 4, 5]], -.5, .5)
        P = P + dp
    return P

def _citer(a0, cb0, p, W, its=4):
    p = p.copy(); faw = np.conj(np.fft.rfft2(a0*W)); Fa = np.fft.rfft2(a0)
    for it in range(its):
        U = p[0]+p[1]*x+p[2]*y; V = p[3]+p[4]*x+p[5]*y
        bw = _warp(cb0, U, V)
        if CROB:
            e = nd.gaussian_filter((bw - a0)**2, 1.5); m = 1.0/(1.0 + e/(CROB*np.median(e) + 1e-12)); Wm = W*m
            faw = np.conj(np.fft.rfft2(a0*Wm))
        else: Wm = W
        c = _xc(faw, bw)[H2-2:H2+3, H2-2:H2+3] + _xc(np.conj(np.fft.rfft2(bw*Wm)), a0)[H2-2:H2+3, H2-2:H2+3][::-1, ::-1]
        i, j = np.unravel_index(np.argmax(c), c.shape); i = min(max(i, 1), 3); j = min(max(j, 1), 3)
        du = j-2+_p3(c[i, j-1], c[i, j], c[i, j+1]); dv = i-2+_p3(c[i-1, j], c[i, j], c[i+1, j])
        p[0] += du; p[3] += dv
        if abs(du)+abs(dv) < 1e-3: break
    q = 0.5*c[i, j]/np.sqrt((a0*a0*W).sum()*(bw*bw*W).sum() + 1e-12)
    r = bw - a0; gy, gx = _grad(0.5*(a0 + bw))
    var = np.array([np.sum(W**2*r**2*gx**2)/(np.sum(W*gx**2)**2 + 1e-12), np.sum(W**2*r**2*gy**2)/(np.sum(W*gy**2)**2 + 1e-12)])
    return p, q, var

KAP = float('0'); CROB = float('8'); QCOM = float('0'); FINLK = int('0'); BATCH = int('1'); TRB = float('0'); TRE = float('14')
def _tp(t):
    t = np.abs(t); return np.where(t <= TRB, 1.0, np.where(t >= TRE, 0.0, 0.5 + 0.5*np.cos(np.pi*(t - TRB)/max(TRE - TRB, 1e-9))))
TMASK = _tp(X - CC)*_tp(Y - CC)
TSD = float('0'); ALO = float('0.8'); AHI = float('1.3'); DENS = float('0'); DTH = float('1.5'); DLO = float('0.75'); DHI = float('1.2'); G0F = float('0.02'); G1F = float('0.04'); FAV = float('0'); GD = float('1.0'); VMAX = float('99'); COMP = float('0'); PT1 = int('0'); CIT = int('4'); F1 = int('4'); F2 = int('4'); TOL1 = float('0.005'); POOL = int('0'); BLALL = float('8'); TOPK = int('2'); FA = float('0.5'); TB0 = float('1'); TB1 = float('1'); DRIFT = float('99'); GMAX = float('99'); DISK = float('99'); SWD = float('16')
RR = np.hypot(*np.mgrid[-10:11, -10:11])
WD = np.exp(-((np.mgrid[:128, :128] - 63.5)**2).sum(0)/(2*SWD**2))
def _wide(a, b, R=10):
    S = np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(a*WD))*np.fft.rfft2(b), s=(128, 128)))[64-R:65+R, 64-R:65+R] + np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(b*WD))*np.fft.rfft2(a), s=(128, 128)))[64-R:65+R, 64-R:65+R][::-1, ::-1]
    return S
def _estimate48(A, B, bpad=None, Sw=None):
    A = np.asarray(A, float); B = np.asarray(B, float)
    a0 = A if NORMFULL else _norm(A); b0 = B if NORMFULL else _norm(B)
    R = 10
    fa0, fb0 = np.fft.rfft2(a0), np.fft.rfft2(b0)
    S = np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(a0*W8))*fb0, s=(N, N)))[H2-R:H2+1+R, H2-R:H2+1+R] \
        + np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(b0*W8))*fa0, s=(N, N)))[H2-R:H2+1+R, H2-R:H2+1+R][::-1, ::-1]
    if Sw is not None and KAP: S = S/max(S.max(), 1e-9) + KAP*Sw/max(Sw.max(), 1e-9)
    S = np.where(RR <= DISK, S, S.min())
    i, j = np.unravel_index(np.argmax(S), S.shape); i = min(max(i, 1), 2*R-1); j = min(max(j, 1), 2*R-1)
    p0 = np.array([j-R+_p3(S[i, j-1], S[i, j], S[i, j+1]), 0, 0, i-R+_p3(S[i-1, j], S[i, j], S[i+1, j]), 0, 0])
    cb0 = _coef(b0 if bpad is None else bpad)
    pk = (S == nd.maximum_filter(S, 3)) & (S >= REL*S.max()); pk[i-1:i+2, j-1:j+2] = False
    ii, jj = np.nonzero(pk); st = [(p0, gs) for gs in STARTS]
    if len(ii):
        k = np.argmax(S[ii, jj]); p1 = np.array([jj[k]-R, 0, 0, ii[k]-R, 0, 0], float)
        st += [(p1, gs) for gs in STARTS2]
    a1 = nd.gaussian_filter(a0, 1.2); cb1 = nd.gaussian_filter(b0, 1.2); best = None; g1 = _grad(a1); allr = []
    if BATCH:
        Q0 = []
        for pp, gs in st:
            q0 = pp.copy(); q0[gs[0]] = gs[1]; Q0.append(q0)
        QB = _lkb(a1, cb1, np.array(Q0), 6.0, CIT, g1)
    for kk, (pp, gs) in enumerate(st):
        q0 = pp.copy(); q0[gs[0]] = gs[1]
        q = QB[kk] if BATCH else _lk(a1, cb1, q0, 6.0, CIT, g1, 0.02)
        if np.hypot(q[0]-q0[0], q[3]-q0[3]) > DRIFT or np.abs(q[[1, 2, 4, 5]]).max()/10 > GMAX: continue
        bw = _warp(cb0, q[0]+q[1]*x+q[2]*y, q[3]+q[4]*x+q[5]*y)
        cst = -(W7*a0*bw).sum()/np.sqrt((W7*bw*bw).sum() + 1e-12)
        if pp is p0 and gs[1] == 0.0: cst *= 1.0 + MARGIN
        if best is None or cst < best[0]: best = (cst, q)
        allr.append((cst, q, pp is p0))
    if TOPK > 1:
        allr.sort(key=lambda t: t[0]); sel = []
        if POOL:
            g0 = [t for t in allr if t[2]]; g1_ = [t for t in allr if not t[2]]
            allr = g0[:1] + g1_[:1] + g0[1:] + g1_[1:]
        for cst, q, _ in allr:
            if all(np.hypot(q[0]-r[0], q[3]-r[3]) > 0.5 or np.abs(q[[1, 2, 4, 5]] - r[[1, 2, 4, 5]]).max() > GD for r in sel): sel.append(q)
            if len(sel) == TOPK: break
        if DENS:
            c0 = a0[H2-16:H2+16, H2-16:H2+16]; pkm = (c0 == nd.maximum_filter(c0, 3)) & (c0 > DTH)
            rho = max(pkm.sum(), 1)/1024.0; sdens = float(np.clip(np.sqrt(DENS/(2*np.pi*rho))/7.0, DLO, DHI))
        bestf = None; cand = []; a07 = nd.gaussian_filter(a0, 0.7); cb07 = _coef(nd.gaussian_filter(b0, 0.7)); ag07 = _grad(a07); ag0 = _grad(a0)
        for q in sel:
            pq = _lk(a07, cb07, q, 7.0, F1, ag07, TOL1)
            pq = _lk(a0, cb0, pq, LKS, F2, ag0)
            g = np.abs(pq[[1, 2, 4, 5]]).max()/10
            sw = SW0 - (SW0 - SW1)*float(np.clip((g - 0.03)/0.05, 0, 1))
            if DENS: sw = sw*sdens
            Wf = np.exp(-R2/(2*sw*sw)) * (TMASK if TRB else 1.0)
            if FINLK:
                bwq = _warp(cb0, pq[0]+pq[1]*x+pq[2]*y, pq[3]+pq[4]*x+pq[5]*y); pa = pq.copy(); va = np.zeros(2)
                qa = (Wf*a0*bwq).sum()/np.sqrt((Wf*a0*a0).sum()*(Wf*bwq*bwq).sum() + 1e-12)
            else: pa, qa, va = _citer(a0, cb0, pq, Wf)
            if QCOM:
                bwq = _warp(cb0, pa[0]+pa[1]*x+pa[2]*y, pa[3]+pa[4]*x+pa[5]*y); Wc = np.exp(-R2/(2*QCOM**2))
                qa = (Wc*a0*bwq).sum()/np.sqrt((Wc*a0*a0).sum()*(Wc*bwq*bwq).sum() + 1e-12)
            if TSD:
                f_ = float(np.clip(np.sqrt(va.sum())/TSD, ALO, AHI))
                if abs(f_ - 1) > 0.02: Wf = np.exp(-R2/(2*(sw*f_)**2)); pa, qa, va = _citer(a0, cb0, pa, Wf)
            cand.append((qa, pa, va, Wf))
            if bestf is None or qa > bestf[0]: bestf = (qa, pa, va, Wf); pqb = pq
        qa, pa, va, Wf = bestf
        if BLALL:
            pt, qt, vt = _citer(a0, cb0, p0, Wf)
            if QCOM:
                bwq = _warp(cb0, pt[0]+pt[1]*x+pt[2]*y, pt[3]+pt[4]*x+pt[5]*y); Wc = np.exp(-R2/(2*QCOM**2))
                qt = (Wc*a0*bwq).sum()/np.sqrt((Wc*a0*a0).sum()*(Wc*bwq*bwq).sum() + 1e-12)
            cand.append((qt, pt, vt, Wf))
            if PT1 and len(ii): pt1, qt1, vt1 = _citer(a0, cb0, p1, Wf); cand.append((qt1, pt1, vt1, Wf))
            ww = np.array([max(c[0], 1e-6)**BLALL for c in cand])
            ok = np.array([np.hypot(c[1][0], c[1][3]) <= VMAX for c in cand])
            if ok.any(): ww = ww*ok
            out = sum(w_*c[1] for w_, c in zip(ww, cand))/ww.sum()
            if FAV:
                gq = np.abs(pqb[[1, 2, 4, 5]]).max()/10; fa = FAV*float(np.clip(1 - (gq - G0F)/G1F, 0, 1))
                out = (1 - fa)*out + fa*pqb
            if COMP:
                sa = COMP*np.percentile(a0, 99) + 1e-9; bb = b0 if bpad is None else bpad; sb = COMP*np.percentile(bb, 99) + 1e-9
                ac = sa*np.arcsinh(a0/sa); cbc = _coef(sb*np.arcsinh(bb/sb))
                pc, qc, vc = _citer(ac, cbc, out, Wf)
                out = 0.5*(out + pc)
            return float(out[0]), float(out[3])
        pt, qt, vt = _citer(a0, cb0, p0, Wf)
        wa = max(qa, 1e-6)**8; wt = max(qt, 1e-6)**8
        out = (pa*wa + pt*wt)/(wa + wt)
        return float(out[0]), float(out[3])
    p = best[1] if best is not None else p0.copy(); pb = p.copy()
    p = _lk(nd.gaussian_filter(a0, 0.7), _coef(nd.gaussian_filter(b0, 0.7)), p, 7.0, 6)
    p = _lk(a0, cb0, p, LKS, 5)
    if np.hypot(p[0]-pb[0], p[3]-pb[3]) > DRIFT or np.abs(p[[1, 2, 4, 5]]).max()/10 > GMAX: p = pb
    if FIN == 'lk': return float(p[0]), float(p[3])
    g = np.abs(p[[1, 2, 4, 5]]).max()/10
    sw = SW0 - (SW0 - SW1)*float(np.clip((g - 0.03)/0.05, 0, 1))
    Wf = np.exp(-R2/(2*sw*sw))
    if WMAP[0] is not None: Wf = Wf*WMAP[0]
    pa, qa, va = _citer(a0, cb0, p, Wf)
    pt, qt, vt = _citer(a0, cb0, p0, Wf)
    wa = max(qa, 1e-6)**8; wt = max(qt, 1e-6)**8
    out = (pa*wa + pt*wt)/(wa + wt) if BL else pa
    cur = out[[0, 3]].copy(); cv = va.copy(); lam = 1.0
    if FIN == 'avg': cur = (1 - FA)*cur + FA*p[[0, 3]]
    if TB0 < 1:
        pk2 = (S == nd.maximum_filter(S, 3)); pk2[max(i-2,0):i+3, max(j-2,0):j+3] = False; pk2[[0, -1]] = False; pk2[:, [0, -1]] = False
        ii2, jj2 = np.nonzero(pk2)
        if len(ii2):
            k2 = np.argmax(S[ii2, jj2]); r2 = S[ii2[k2], jj2[k2]]/S[i, j]
            wt2 = float(np.clip((r2 - TB0)/(TB1 - TB0), 0, 1))
            if wt2 > 0:
                pq = np.array([jj2[k2]-R, 0, 0, ii2[k2]-R, 0, 0], float)
                p2, q2, v2 = _citer(a0, cb0, pq, Wf)
                if np.hypot(p2[0]-pq[0], p2[3]-pq[3]) < 1.5:
                    h2 = wt2*r2; cur = (cur + h2*p2[[0, 3]])/(1 + h2)
    for sw2 in WIDE:
        pw, qw, vw = _citer(a0, cb0, pa, np.exp(-R2/(2*sw2*sw2)))
        e = pw[[0, 3]]; d2 = np.sum((e - cur)**2/(GAMI**2*(vw + cv) + 1e-6)); lam *= np.exp(-d2)
        cur = lam*e + (1 - lam)*cur; cv = lam*vw + (1 - lam)*cv
    return float(cur[0]), float(cur[1])


# reads only the central 48x48 pixels and not the background
def estimate(A, B, G):
    G0 = G.copy(); A = A - G; B = B - G; o = 64 - N//2
    ps = float('0'); md = int('0')
    if ps: A = nd.gaussian_filter(A, ps); B = nd.gaussian_filter(B, ps)
    if md: A = nd.median_filter(A, md); B = nd.median_filter(B, md)
    if NORMFULL:
        if GW:
            a, g0 = _norm(A, G0); b = _norm(B); Ea = nd.gaussian_filter(a*a, GWS); Eg = nd.gaussian_filter(g0*g0, GWS)
            WMAP[0] = (Ea/(Ea + GW*Eg + 1e-9))[o:o+N, o:o+N]
        else: a = _norm(A); b = _norm(B); WMAP[0] = None
        return _estimate48(a[o:o+N, o:o+N], b[o:o+N, o:o+N], b[o-PAD:o+N+PAD, o-PAD:o+N+PAD], _wide(a, b) if KAP else None)
    return _estimate48(A[o:o+N, o:o+N], B[o:o+N, o:o+N])
