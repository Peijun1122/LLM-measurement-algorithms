import numpy as np
from scipy import ndimage as nd
# r18 = r17 with low-pass 0.55 px and a middle step: the core answer first moves toward a sigma-9 answer by
# 0.5*exp(-(D/0.2)^2), then toward the sigma-16 answer as before (a two-step gated use of the neighbours).
# r17 = r16 with a sharper edge of the core box (logistic width 0.5 px, half width 11.25): more of the core is used at full
# weight, still nothing outside it.
# r16 = r15 + forward/backward average: after re-weighting, the same robust weight is moved into B by the answer and B
# is correlated against A from B's side (exact under a push, since the weight moves with the answer); the two answers
# are averaged (different particle edges, partly independent noise).
# r15 = r14 with a sharper high-pass (Gaussian 3 px instead of 4): less smooth glow that stays still in the match mass.
# r14 = r13 + the integer peak of the compact (box 11) correlation is added as a further candidate layer, so a layer
# that fills the core but is weak in the sigma-8 window can still be chosen by the robust mass.
# r13 = r12 + layer choice by robust mass: every peak of the sigma-8 plane within 75% of the highest (at most 2) is
# measured as in r12, and the one whose re-weighted compact window keeps the most matching mass (sum of
# weight*match^2 inside the core) is taken: the layer that occupies the centre, not the one with the largest window peak.
# r12 = r11 + robust re-weighting of the compact measurement: B is shifted (Fourier) by the current answer, the local
# normalised match of A and shifted B (Gaussian 3 px) is computed, the compact weight is multiplied by match^2 and the
# Newton step repeated (2 rounds). Pixels that do not move with the centre (other layer, lost particles, a pushed
# surrounding) drop out.
# r11 = r10 + the still background pattern is regressed out: G (high-passed like the frames) is fitted locally
# (Gaussian 8 px) to each frame and removed, so glow that varies with the seeding and scaled wall light no longer
# form a zero-displacement peak that does not move with the flow.
# idea: one correlation on brightness-normalised particle images, peak chosen robustly, measured locally.
# 1. A-G, B-G; high-pass (minus Gaussian 4 px); low-pass Gaussian 0.7 px (damps the frequencies where interpolated
#    motion distorts phase).
# 2. local contrast normalisation (divide by local rms, Gaussian 2 px, + 0.3 global std) and arcsinh compression
#    (scale 1.5 std): dim and bright regions, dim and bright particles all count about equally.
# 3. peak: integer maximum of the correlation with a Gaussian weight sigma 8 on A, inside |u| <= 8.5 px (physical range).
# 4. Newton on the Fourier-interpolated surface (weight on A only, so a push of B moves the surface exactly): sigma 8,
#    then a compact box (half width 11, inside the 24x24 core), each limited to 1.5 px; finally moved toward a wide
#    (sigma 16) answer by 0.7*exp(-(D/0.25)^2), D their difference (neighbours used only where they agree).
N = 128; K = np.fft.fftfreq(N) * 2 * np.pi; IK = 1j * K
Y, X = np.mgrid[:N, :N].astype(float); R2 = (X - 63.5) ** 2 + (Y - 63.5) ** 2
WS = np.exp(-R2 / (2 * 8.0 ** 2)); WW = np.exp(-R2 / (2 * 16.0 ** 2))
_t = lambda z: 1 / (1 + np.exp((np.abs(z - 63.5) - 11.25) / 0.5)); WF = _t(X) * _t(Y)
RMAX = 8.5; LIM = 1.5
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
def _hp(a): return nd.gaussian_filter(a - nd.gaussian_filter(a, 3.0), 0.55)
def _prep(I, G, g):
    a = _hp(I - G)
    a = a - nd.gaussian_filter(a * g, 8.0) / (nd.gaussian_filter(g * g, 8.0) + 0.1 * (g * g).mean() + 1e-12) * g
    a = a / (np.sqrt(nd.gaussian_filter(a * a, 2.0)) + 0.3 * a.std() + 1e-9)
    return np.arcsinh(a / (1.5 * a.std() + 1e-9))
def _C(a, w, Fb):
    aw = (a - (a * w).sum() / w.sum()) * w
    return np.conj(np.fft.fft2(aw)) * Fb / (N * N)
def _meas(a, Fb, p0):
    u, v = _newton(_C(a, WS, Fb), *p0, lim=LIM) or p0
    r = _newton(_C(a, WF, Fb), u, v, lim=LIM)
    if r is None: return np.array([u, v]), np.array([u, v]), 0.0
    uc = np.array(r); M = 0.0
    for _ in range(2):
        bs = np.fft.ifft2(Fb * np.exp(1j * (K[None, :] * uc[0] + K[:, None] * uc[1]))).real
        mm = nd.gaussian_filter(a * bs, 3.0) / np.sqrt(nd.gaussian_filter(a * a, 3.0) * nd.gaussian_filter(bs * bs, 3.0) + 1e-12)
        q = WF * np.clip(mm, 0, 1) ** 2; M = q.sum()
        r2 = _newton(_C(a, q, Fb), uc[0], uc[1], lim=1.0)
        if r2 is not None: uc = np.array(r2)
    qb = np.fft.ifft2(np.fft.fft2(q) * np.exp(-1j * (K[None, :] * uc[0] + K[:, None] * uc[1]))).real
    b = np.fft.ifft2(Fb).real; Cb = np.conj(np.fft.fft2(qb * (b - (b * qb).sum() / qb.sum()))) * np.fft.fft2(a) / (N * N)
    rb = _newton(Cb, -uc[0], -uc[1], lim=1.0)
    if rb is not None: uc = 0.5 * uc - 0.5 * np.array(rb)
    return np.array([u, v]), uc, M
def estimate(A, B, G):
    g = _hp(G); a = _prep(A, G, g); b = _prep(B, G, g); Fb = np.fft.fft2(b)
    CS = _C(a, WS, Fb)
    c = np.fft.fftshift(np.fft.ifft2(CS).real); R = 10; S = c[64 - R:65 + R, 64 - R:65 + R]
    jj, ii = np.meshgrid(np.arange(-R, R + 1), np.arange(-R, R + 1)); S = np.where(np.hypot(ii, jj) <= RMAX, S, -np.inf)
    pk = (S == nd.maximum_filter(S, 3)) & (S >= 0.75 * S[np.isfinite(S)].max()); pi, pj = np.nonzero(pk)
    o = np.argsort(-S[pi, pj])[:2]; cands = [(float(pj[k] - R), float(pi[k] - R)) for k in o]
    cf = np.fft.fftshift(np.fft.ifft2(_C(a, WF, Fb)).real)[64 - R:65 + R, 64 - R:65 + R]; cf = np.where(np.isfinite(S), cf, -np.inf)
    i2, j2 = np.unravel_index(np.argmax(cf), cf.shape); p2 = (float(j2 - R), float(i2 - R))
    if all(abs(p2[0] - q[0]) + abs(p2[1] - q[1]) > 1.5 for q in cands): cands.append(p2)
    res = [_meas(a, Fb, p) for p in cands]
    k = int(np.argmax([r[2] for r in res]))
    (u, v), uc, M = res[k]
    rm = _newton(_C(a, np.exp(-R2 / (2 * 9.0 ** 2)), Fb), u, v, lim=LIM)
    if rm is not None: uc = uc + 0.5 * np.exp(-np.sum((np.array(rm) - uc) ** 2) / 0.2 ** 2) * (np.array(rm) - uc)
    rw = _newton(_C(a, WW, Fb), u, v, lim=LIM)
    if rw is None: return float(uc[0]), float(uc[1])
    uw = np.array(rw); beta = 0.7 * np.exp(-np.sum((uw - uc) ** 2) / 0.25 ** 2)
    out = uc + beta * (uw - uc)
    return float(out[0]), float(out[1])
