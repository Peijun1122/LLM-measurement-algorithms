import numpy as np
# idea: local contrast normalisation, wide centre-weighted correlation for the integer peak (search +-9 px), then
# iterative window shifting: warp B by the current displacement (cubic), correlate a Gaussian (sigma 6) centre window,
# 3-point parabolic sub-pixel fit, repeat until the residual shift vanishes (translation only, no gradient model)
from scipy import ndimage as nd

N = 48
Y, X = np.mgrid[:N, :N].astype(float)
R2 = (X-23.5)**2 + (Y-23.5)**2

def _norm(I):
    h = I - nd.gaussian_filter(I, 3.0)
    s = np.sqrt(nd.gaussian_filter(h*h, 4.0))
    return h/(s + 0.25*np.sqrt((h*h).mean()) + 1e-9)

def _p3(l, m, r):
    d = l - 2*m + r
    return 0.0 if d >= 0 else float(np.clip(0.5*(l - r)/d, -0.5, 0.5))

def _corr(a, b, w):
    return np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a*w))*np.fft.fft2(b)).real)

def estimate(A, B):
    A = np.asarray(A, float); B = np.asarray(B, float)
    a0 = _norm(A); b0 = _norm(B)
    R = 9
    S = _corr(a0, b0, np.exp(-R2/(2*8.0**2)))[24-R:25+R, 24-R:25+R]
    i, j = np.unravel_index(np.argmax(S), S.shape); i = min(max(i, 1), 2*R-1); j = min(max(j, 1), 2*R-1)
    u = j-R+_p3(S[i, j-1], S[i, j], S[i, j+1]); v = i-R+_p3(S[i-1, j], S[i, j], S[i+1, j])
    w = np.exp(-R2/(2*6.0**2))
    for it in range(4):
        bw = nd.map_coordinates(b0, [Y+v, X+u], order=3, mode='nearest')
        c = _corr(a0, bw, w)[22:27, 22:27]
        i, j = np.unravel_index(np.argmax(c), c.shape); i = min(max(i, 1), 3); j = min(max(j, 1), 3)
        du = j-2+_p3(c[i, j-1], c[i, j], c[i, j+1]); dv = i-2+_p3(c[i-1, j], c[i, j], c[i+1, j])
        u += du; v += dv
        if abs(du)+abs(dv) < 1e-3: break
    return float(u), float(v)
