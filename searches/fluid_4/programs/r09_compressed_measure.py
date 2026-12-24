import numpy as np
from scipy import ndimage as nd
# r09 = r08 with the measurement also on arcsinh-compressed images (scale 1.5 std): bright particles no longer dominate
# the correlation, more particles share the vote, less split noise.
# r08 = r07 + gated shrink: the compact answer moves toward a wide (Gaussian sigma 16) answer by 0.7*exp(-(D/0.25)^2),
# D = their difference; neighbours help only where they move like the centre (a push of the surroundings makes them
# disagree, so they drop out).
# idea: choose the peak robustly, measure it locally.
# 1. A-G, B-G, high-pass (minus Gaussian 4 px), low-pass Gaussian 0.7 px.
# 2. selection: correlation of intensity-compressed images (arcsinh, scale = 1 std, so every particle counts about
#    equally and one bright chance pair cannot win) with a Gaussian weight sigma 8 on A; integer peak inside the
#    physical range |u| <= 9.5 px.
# 3. measurement: on the linear images, Newton on the Fourier-interpolated correlation surface, first with the sigma-8
#    weight, then with a compact box weight (half width 11 px, soft edge) that lies inside the central 24x24 core, each
#    step limited to 1.5 px from its start. The weight is on A only, so a push of B shifts the surface exactly.
N = 128; K = np.fft.fftfreq(N) * 2 * np.pi; IK = 1j * K
Y, X = np.mgrid[:N, :N].astype(float); R2 = (X - 63.5) ** 2 + (Y - 63.5) ** 2
WS = np.exp(-R2 / (2 * 8.0 ** 2))
_t = lambda z: 1 / (1 + np.exp(np.abs(z - 63.5) - 11.0)); WF = _t(X) * _t(Y)
RMAX = 8.5; LIM = 1.5; WW = np.exp(-R2 / (2 * 16.0 ** 2))
def _newton(C, u, v, its=10, lim=99):
    u0, v0 = u, v
    for _ in range(its):
        ex = np.exp(IK * u); ey = np.exp(IK * v); M = C * ex[None, :]; t = ey @ M
        fx = (t * IK).sum(); fxx = (t * IK * IK).sum(); ty = (ey * IK) @ M; fy = ty.sum(); fxy = (ty * IK).sum(); fyy = ((ey * IK * IK) @ M).sum()
        g = np.array([fx.real, fy.real]); H = np.array([[fxx.real, fxy.real], [fxy.real, fyy.real]]); ev = np.linalg.eigvalsh(H)
        s = -np.linalg.solve(H, g) if ev.max() < 0 else g / (abs(ev).max() + 1e-12)
        s = np.clip(s, -.5, .5); u += s[0]; v += s[1]
        if abs(u - u0) > lim or abs(v - v0) > lim: return None
        if abs(s).sum() < 1e-5: break
    return u, v
def _prep(I, G):
    a = I - G; a = a - nd.gaussian_filter(a, 4.0)
    return nd.gaussian_filter(a, 0.7)
def _C(a, w, Fb):
    aw = (a - (a * w).sum() / w.sum()) * w
    return np.conj(np.fft.fft2(aw)) * Fb / (N * N)
def estimate(A, B, G):
    a = _prep(A, G); b = _prep(B, G)
    sa = a.std() + 1e-9; sb = b.std() + 1e-9
    C = _C(np.arcsinh(a / sa), WS, np.fft.fft2(np.arcsinh(b / sb)))
    a = np.arcsinh(a / (1.5 * sa)); b = np.arcsinh(b / (1.5 * sb)); Fb = np.fft.fft2(b)
    c = np.fft.fftshift(np.fft.ifft2(C).real); R = 10; S = c[64 - R:65 + R, 64 - R:65 + R]
    jj, ii = np.meshgrid(np.arange(-R, R + 1), np.arange(-R, R + 1)); S = np.where(np.hypot(ii, jj) <= RMAX, S, -np.inf)
    i, j = np.unravel_index(np.argmax(S), S.shape); p0 = (float(j - R), float(i - R))
    u, v = _newton(_C(a, WS, Fb), *p0, lim=LIM) or p0
    r = _newton(_C(a, WF, Fb), u, v, lim=LIM)
    if r is None: return float(u), float(v)
    uc = np.array(r); rw = _newton(_C(a, WW, Fb), u, v, lim=LIM)
    if rw is None: return float(uc[0]), float(uc[1])
    uw = np.array(rw); beta = 0.7 * np.exp(-np.sum((uw - uc) ** 2) / 0.25 ** 2)
    out = uc + beta * (uw - uc)
    return float(out[0]), float(out[1])
