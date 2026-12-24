import numpy as np
from scipy import ndimage as nd
# idea: background removed (A-G, B-G), high-pass (minus Gaussian 4 px), light low-pass (Gaussian 0.5 px, damps the
# frequencies where interpolated pushes distort phase); cross-correlation with a Gaussian weight (sigma 8) on A only, so a
# shift of B shifts the correlation surface exactly; integer peak in +-10 px, then Newton on the Fourier (sinc)
# interpolated surface for the continuous maximum.
N = 128; K = np.fft.fftfreq(N) * 2 * np.pi; IK = 1j * K
Y, X = np.mgrid[:N, :N].astype(float); R2 = (X - 63.5) ** 2 + (Y - 63.5) ** 2
W = np.exp(-R2 / (2 * 8.0 ** 2))
def _newton(C, u, v, its=10):
    for _ in range(its):
        ex = np.exp(IK * u); ey = np.exp(IK * v); M = C * ex[None, :]; t = ey @ M
        fx = (t * IK).sum(); fxx = (t * IK * IK).sum(); ty = (ey * IK) @ M; fy = ty.sum(); fxy = (ty * IK).sum(); fyy = ((ey * IK * IK) @ M).sum()
        g = np.array([fx.real, fy.real]); H = np.array([[fxx.real, fxy.real], [fxy.real, fyy.real]]); ev = np.linalg.eigvalsh(H)
        s = -np.linalg.solve(H, g) if ev.max() < 0 else g / (abs(ev).max() + 1e-12)
        s = np.clip(s, -.5, .5); u += s[0]; v += s[1]
        if abs(s).sum() < 1e-5: break
    return u, v
def _prep(I, G):
    a = I - G; a = a - nd.gaussian_filter(a, 4.0)
    return nd.gaussian_filter(a, 0.5)
def estimate(A, B, G):
    a = _prep(A, G); b = _prep(B, G)
    a = (a - (a * W).sum() / W.sum()) * W
    C = np.conj(np.fft.fft2(a)) * np.fft.fft2(b) / (N * N)
    c = np.fft.fftshift(np.fft.ifft2(C).real); R = 10; S = c[64 - R:65 + R, 64 - R:65 + R]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    u, v = _newton(C, float(j - R), float(i - R))
    return float(u), float(v)
