import numpy as np
from scipy import ndimage as nd
# r19: r16 + layer mask: if a second, different displacement also matches, pixels that match the other layer better (local sigma 2.5) are removed from the final refinement weight, so the other layer does not bias the sub-pixel value.
# map (+-10 px); each candidate refined by iterative Fourier-shift window shifting with a centre Gaussian (sigma 8) and a
# 3-point Gaussian peak fit; the candidate with the best centre-weighted (sigma 7) normalised correlation wins.
N = 128; C = 63.5
Y, X = np.mgrid[:N, :N].astype(float); R2 = (X-C)**2 + (Y-C)**2
KY = np.fft.fftfreq(N)[:, None]; KX = np.fft.rfftfreq(N)[None, :]
SR, SS = 9., 8.
def gw(s): return np.exp(-R2/(2*s*s))
W10, W8, W7, W6 = gw(10.), gw(SR), gw(SS), gw(6.)

def prep(I, G):
    h = I - G
    return np.maximum(h - nd.gaussian_filter(h, 6.0), 0)

def shift(Fb, d):                      # returns b(x + d)
    return np.fft.irfft2(Fb*np.exp(2j*np.pi*(KX*d[0] + KY*d[1])), s=(N, N))

def xc(f, g):                          # c(d) = sum f(x) g(x+d), d centred at index 64
    return np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(f))*np.fft.rfft2(g), s=(N, N)))

def g3(l, m, r):
    l, m, r = (max(v, 1e-6*abs(m)+1e-12) for v in (l, m, r))
    L, M, Rr = np.log(l), np.log(m), np.log(r); d = L - 2*M + Rr
    return 0.0 if d >= 0 else float(np.clip(0.5*(L - Rr)/d, -0.6, 0.6))

def ncc(a, bs, W):
    return (W*a*bs).sum()/np.sqrt((W*a*a).sum()*(W*bs*bs).sum() + 1e-12)

def refine(a, Fb, d, W, its=6, Fa=None):
    d = np.array(d, float)
    for _ in range(its):
        bs = shift(Fb, d/2); as_ = shift(Fa, -d/2)
        c = xc(as_*W, bs)[62:67, 62:67] + xc(bs*W, as_)[62:67, 62:67][::-1, ::-1]
        i, j = np.unravel_index(np.argmax(c), c.shape); i = min(max(i, 1), 3); j = min(max(j, 1), 3)
        du = j-2 + g3(c[i, j-1], c[i, j], c[i, j+1]); dv = i-2 + g3(c[i-1, j], c[i, j], c[i+1, j])
        d += (du, dv)
        if abs(du) + abs(dv) < 2e-3: break
    return d

def estimate(A, B, G):
    a = prep(np.asarray(A, float), G); b = prep(np.asarray(B, float), G)
    R = 10
    c = xc(a*W10, b); e = xc(W10, b*b)
    S = c/np.sqrt(np.maximum(e, 1e-12)*(W10*a*a).sum())
    S = S[64-R:65+R, 64-R:65+R]
    S6 = xc(a*W6, b)/np.sqrt(np.maximum(xc(W6, b*b), 1e-12)*(W6*a*a).sum()); S6 = S6[64-R:65+R, 64-R:65+R]
    cand = []
    for M in (S, S6):
        pk = (M == nd.maximum_filter(M, 3)) & (M >= 0.35*M.max())
        ii, jj = np.nonzero(pk); o = np.argsort(-M[ii, jj])[:4]
        cand += [(jj[k]-R, ii[k]-R) for k in o if (jj[k]-R, ii[k]-R) not in cand]
    Fb = np.fft.rfft2(b); Fa = np.fft.rfft2(a); res = []
    for c0 in cand:
        d = refine(a, Fb, c0, W8, its=2, Fa=Fa)
        res.append((ncc(shift(Fa, -d/2), shift(Fb, d/2), W7), tuple(d)))
    res.sort(key=lambda t: -t[0]); best = None
    for _, d0 in res[:2]:
        d = refine(a, Fb, d0, W8, Fa=Fa)
        q = ncc(shift(Fa, -d/2), shift(Fb, d/2), W7)
        if best is None or q > best[0]: best = (q, d)
    Wm = W8
    if len(res) > 1:
        alt = [np.array(t[1]) for t in res[1:] if np.hypot(*(np.array(t[1])-best[1])) > 1.5]
        if alt:
            m = []
            for dd in (best[1], alt[0]):
                as_, bs = shift(Fa, -dd/2), shift(Fb, dd/2)
                m.append(nd.gaussian_filter(as_*bs, 2.5)/np.sqrt(nd.gaussian_filter(as_*as_, 2.5)*nd.gaussian_filter(bs*bs, 2.5) + 1e-9))
            Wm = W8*nd.gaussian_filter((m[0] >= m[1]).astype(float), 1.5)
            if Wm.sum() < 0.3*W8.sum(): Wm = W8
            else: best = (best[0], refine(a, Fb, best[1], Wm, Fa=Fa))
    d = lk(Fa, Fb, best[1], Wm)
    if np.hypot(*(d-best[1])) > 0.5: d = best[1]
    return float(d[0]), float(d[1])

KXf = np.fft.fftfreq(N)[None, :]
def lk(Fa, Fb, d, W, its=4):
    d = np.array(d, float); kx = 2j*np.pi*KX; ky = 2j*np.pi*KY
    for _ in range(its):
        Sa = np.exp(2j*np.pi*(KX*(-d[0]/2) + KY*(-d[1]/2))); Sb = np.exp(2j*np.pi*(KX*(d[0]/2) + KY*(d[1]/2)))
        A2, B2 = Fa*Sa, Fb*Sb
        a_ = np.fft.irfft2(A2, s=(N, N)); b_ = np.fft.irfft2(B2, s=(N, N))
        gx = 0.5*np.fft.irfft2((A2+B2)*kx, s=(N, N)); gy = 0.5*np.fft.irfft2((A2+B2)*ky, s=(N, N))
        al = np.sqrt((W*a_*a_).sum()/((W*b_*b_).sum()+1e-12)); r = al*b_ - a_
        H = np.array([[(W*gx*gx).sum(), (W*gx*gy).sum()], [(W*gx*gy).sum(), (W*gy*gy).sum()]]) + 1e-9*np.eye(2)
        dd = -np.linalg.solve(H, [(W*gx*r).sum(), (W*gy*r).sum()]); dd = np.clip(dd, -0.5, 0.5); d += dd
        if abs(dd).sum() < 1e-3: break
    return d
