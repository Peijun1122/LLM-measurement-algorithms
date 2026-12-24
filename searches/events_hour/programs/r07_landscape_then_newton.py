import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
# Global slice-correlation landscape (r06, two stages) for the basin, then Newton refinement to convergence on the windowed contrast of the warped event image (r05). Thinning by a hash of the event time. Multi-slice correlation landscape: split the window into 6 time slices, image each slice (per polarity, centre-weighted in the warped frame),
# cross-correlate every pair of slices by FFT; the sharpness of the sum over slices, without same-slice pairs, is J(d) = sum_ab C_ab(d * (c_b - c_a)).
# Read J on a velocity grid, take the peak, re-warp and repeat on a finer grid (coarse to fine), parabolic finish.
_N = 96; _NT = 6; _GC = {}
_k = 2 * np.pi * np.fft.fftfreq(_N); _kr = 2 * np.pi * np.fft.rfftfreq(_N); _K2 = _k[:, None] ** 2 + _kr[None, :] ** 2
def _stage(x, y, tw, pol, sl, cen, w0, R, step, sig, sw):
    X = x - w0[0] * tw; Y = y - w0[1] * tw
    a = np.exp(-(X * X + Y * Y) / (2 * sw * sw)); s = a.sum() + 1e-12
    gx = X + 34; gy = Y + 34; i = np.floor(gx); j = np.floor(gy); fx = gx - i; fy = gy - j
    ok = (i >= 0) & (j >= 0) & (i < 67) & (j < 67)
    k = ((sl * 2 + pol) * _N * _N + j * _N + i)[ok].astype(np.int64); fx, fy, a = fx[ok], fy[ok], a[ok]; M = 2 * _NT * _N * _N
    I = np.bincount(np.concatenate((k, k + 1, k + _N, k + _N + 1)), np.concatenate((a * (1 - fx) * (1 - fy), a * fx * (1 - fy), a * (1 - fx) * fy, a * fx * fy)), M).reshape(_NT, 2, _N, _N)
    if sig not in _GC: _GC[sig] = np.exp(-0.5 * _K2 * sig * sig)
    F = np.fft.rfft2(I) * _GC[sig]
    g = np.arange(-R, R + 1e-9, step); U, V = np.meshgrid(g, g, indexing='xy'); J = np.zeros(U.shape)
    for A in range(_NT):
        for B in range(A + 1, _NT):
            C = np.fft.irfft2((np.conj(F[A]) * F[B]).sum(0), (_N, _N))  # C(s) = sum_x I_A(x) I_B(x + s)
            d = cen[B] - cen[A]
            J += map_coordinates(C, [(V * d) % _N, (U * d) % _N], order=1, mode='grid-wrap')
    J /= s * s
    r, c = np.unravel_index(np.argmax(J), J.shape); du, dv = g[c], g[r]
    if 0 < r < len(g) - 1 and 0 < c < len(g) - 1:
        f0 = J[r, c]; gxx = J[r, c + 1] - 2 * f0 + J[r, c - 1]; gyy = J[r + 1, c] - 2 * f0 + J[r - 1, c]
        gxy = (J[r + 1, c + 1] - J[r + 1, c - 1] - J[r - 1, c + 1] + J[r - 1, c - 1]) / 4
        H = np.array([[gxx, gxy], [gxy, gyy]]); gr = np.array([(J[r, c + 1] - J[r, c - 1]) / 2, (J[r + 1, c] - J[r - 1, c]) / 2])
        if np.all(np.linalg.eigvalsh(H) < 0):
            dd = -np.linalg.solve(H, gr)
            if np.all(np.abs(dd) <= 1): du += dd[0] * step; dv += dd[1] * step
    return np.array([w0[0] + du, w0[1] + dv])
_G = 80; _H = _G // 2
def _J(x, y, t, pol, u, v, sig, sw):
    X = x - u * t; Y = y - v * t
    a = np.exp(-(X * X + Y * Y) / (2 * sw * sw))
    gx = X + _H; gy = Y + _H; i = np.floor(gx); j = np.floor(gy); fx = gx - i; fy = gy - j
    ok = (i >= 0) & (j >= 0) & (i < _G - 1) & (j < _G - 1)
    k = (pol * _G * _G + j * _G + i)[ok].astype(np.int64); fx = fx[ok]; fy = fy[ok]; a = a[ok]; N = 2 * _G * _G
    I = (np.bincount(k, a * (1 - fx) * (1 - fy), N) + np.bincount(k + 1, a * fx * (1 - fy), N)
         + np.bincount(k + _G, a * (1 - fx) * fy, N) + np.bincount(k + _G + 1, a * fx * fy, N)).reshape(2, _G, _G)
    S = gaussian_filter(I, (0, sig, sig), mode='constant', truncate=3.0)
    s = a.sum() + 1e-12
    return float((S * S).sum()) / (s * s)
def estimate(x, y, t, p):
    if t.size < 16: return 0.0, 0.0
    T = 0.05; pol = (p > 0).astype(np.int64)
    if t.size > 8000:
        h = np.mod(np.round(t * 1e7) * 0.6180339887498949 + pol * 0.37, 1.0); k = h < 8000.0 / t.size
        x, y, t, pol = x[k], y[k], t[k], pol[k]
    tw = t / T; sl = np.clip(((tw + 0.5) * _NT).astype(np.int64), 0, _NT - 1)
    cen = np.array([tw[sl == a].mean() if np.any(sl == a) else (a + 0.5) / _NT - 0.5 for a in range(_NT)])
    sw = 12.0
    w = _stage(x, y, tw, pol, sl, cen, np.zeros(2), 32.0, 1.0, 2.0, sw)
    w = _stage(x, y, tw, pol, sl, cen, w, 2.5, 0.25, 1.3, sw)
    best = (0, w[0], w[1])
    u, v = best[1], best[2]; h = 0.12
    for it in range(4):
        f0 = _J(x, y, tw, pol, u, v, 1.0, sw)
        fxp = _J(x, y, tw, pol, u + h, v, 1.0, sw); fxm = _J(x, y, tw, pol, u - h, v, 1.0, sw)
        fyp = _J(x, y, tw, pol, u, v + h, 1.0, sw); fym = _J(x, y, tw, pol, u, v - h, 1.0, sw)
        fpp = _J(x, y, tw, pol, u + h, v + h, 1.0, sw); fmm = _J(x, y, tw, pol, u - h, v - h, 1.0, sw)
        gxx = (fxp - 2 * f0 + fxm) / h ** 2; gyy = (fyp - 2 * f0 + fym) / h ** 2
        gxy = ((fpp - fxp - fyp + f0) + (fmm - fxm - fym + f0)) / (2 * h * h)
        g = np.array([(fxp - fxm) / (2 * h), (fyp - fym) / (2 * h)]); Hm = np.array([[gxx, gxy], [gxy, gyy]])
        lam, Q = np.linalg.eigh(Hm); lam = -np.maximum(np.abs(lam), 1e-9 * np.abs(lam).max() + 1e-30)
        d = -(Q @ ((Q.T @ g) / lam)); n = np.hypot(*d)
        if n > 0.3: d *= 0.3 / n
        u += d[0]; v += d[1]
        if n < 0.005: break
    return float(u / T), float(v / T)
