import numpy as np
from scipy import ndimage as nd
# r09: r02 + two-layer segmentation: if two refined candidates both match, pixels are assigned to the layer that matches locally (sigma 3) and the answer is the layer mean over the central 10x10 pixels.
# map (+-10 px); each candidate refined by iterative Fourier-shift window shifting with a centre Gaussian (sigma 8) and a
# 3-point Gaussian peak fit; the candidate with the best centre-weighted (sigma 7) normalised correlation wins.
N = 128; C = 63.5
Y, X = np.mgrid[:N, :N].astype(float); R2 = (X-C)**2 + (Y-C)**2
KY = np.fft.fftfreq(N)[:, None]; KX = np.fft.rfftfreq(N)[None, :]
def gw(s): return np.exp(-R2/(2*s*s))
W10, W8, W7 = gw(10.), gw(8.), gw(7.)

def prep(I, G):
    h = I - G
    return h - nd.gaussian_filter(h, 4.0)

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

def refine(a, Fb, d, W, its=5):
    d = np.array(d, float)
    for _ in range(its):
        bs = shift(Fb, d)
        c = xc(a*W, bs)[62:67, 62:67]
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
    pk = (S == nd.maximum_filter(S, 3)) & (S >= 0.5*S.max())
    ii, jj = np.nonzero(pk); o = np.argsort(-S[ii, jj])[:3]
    Fb = np.fft.rfft2(b); best = None; res = []
    for k in o:
        d = refine(a, Fb, (jj[k]-R, ii[k]-R), W8)
        q = ncc(a, shift(Fb, d), W7)
        res.append((q, d))
        if best is None or q > best[0]: best = (q, d)
    res.sort(key=lambda t: -t[0])
    if len(res) < 2: return float(best[1][0]), float(best[1][1])
    (q1, d1), (q2, d2) = res[0], res[1]
    if np.hypot(*(d1-d2)) < 1.5 or q2 < 0.6*q1: return float(d1[0]), float(d1[1])
    m = []
    for d in (d1, d2):
        bs = shift(Fb, d); m.append(nd.gaussian_filter(a*bs, 3.0)/np.sqrt(nd.gaussian_filter(a*a, 3.0)*nd.gaussian_filter(bs*bs, 3.0) + 1e-9))
    lab = nd.gaussian_filter((m[0] >= m[1]).astype(float), 2.0)[59:69, 59:69].mean()
    if lab > 0.85 or lab < 0.15:
        d = d1 if lab > 0.5 else d2; return float(d[0]), float(d[1])
    out = lab*d1 + (1-lab)*d2
    return float(out[0]), float(out[1])
