# Contrast maximisation without pixel-grid lock-in: coarse search on the space-time autocorrelation of exact-position Fourier modes (16 time slices, sigma 3 px),
# then Newton on the variance of a Gaussian-splatted (sigma 1 px, exact sub-pixel) image of warped events, time-sliced so sub-pixel shifts are Fourier phases; events weighted by a centred Gaussian (r=11 px) in warped coordinates.
import numpy as np
from scipy import ndimage
T = 0.05
P = dict(cB=16, csig=3.0, cvmax=700., cdv=20., cM=12, cn=3000, fB=8, fsig=1.0, fn=72, rw=11.0, wtype="gauss", outer=2, newt=6, fmax=20000, R=3)
def _sel(t, m):
    n = len(t)
    if n <= m: return np.ones(n, bool)
    h = t * 1e7 * 0.6180339887; return (h - np.floor(h)) < m / n
def _pow(z, M):
    Pw = np.empty((M + 1, z.size), complex); Pw[0] = 1.0; Pw[1:] = np.cumprod(np.broadcast_to(z, (M, z.size)), axis=0); return Pw
def coarse(x, y, t, p, B, sig, vmax, dv, M, nmax, Lp=128):
    k = _sel(t, nmax); x, y, t, p = x[k], y[k], t[k], p[k]
    db = T / B; kb = np.clip(((t + T / 2) / db).astype(int), 0, B - 1); g = kb * 2 + (p > 0)
    o = np.argsort(g, kind="stable"); x, y, g = x[o], y[o], g[o]; ed = np.concatenate(([0], np.cumsum(np.bincount(g, minlength=2 * B))))
    k0 = 2 * np.pi / Lp; Px = _pow(np.exp(-1j * k0 * x), M); Ex = np.concatenate((np.conj(Px[:0:-1]), Px), 0); Ey = _pow(np.exp(-1j * k0 * y), M)
    F = np.zeros((B, 2, 2 * M + 1, M + 1), complex)
    for gi in range(2 * B):
        a, b = ed[gi], ed[gi + 1]
        if b > a: F[gi // 2, gi % 2] = Ex[:, a:b] @ Ey[:, a:b].T
    mx = np.arange(-M, M + 1)[:, None]; ny = np.arange(M + 1)[None, :]; Gk = np.exp(-(k0 ** 2) * (mx ** 2 + ny ** 2) * sig ** 2) * np.where(ny == 0, 0.5, 1.0)
    us = np.arange(-vmax, vmax + 1e-9, dv); U, Vv = np.meshgrid(us, us, indexing="ij"); J = np.zeros(U.shape)
    S = np.zeros((B - 1, Lp, Lp // 2 + 1), complex)
    for L in range(1, B):
        S[L - 1, mx[:, 0] % Lp, :M + 1] = (F[L:] * np.conj(F[:-L])).sum(axis=(0, 1)) * Gk
    A = np.fft.irfft2(S, s=(Lp, Lp))
    Af = A.reshape(B - 1, -1)
    for L in range(1, B):
        a = U * (L * db); b = Vv * (L * db); i0 = np.floor(a); j0 = np.floor(b); fa = a - i0; fb = b - j0; i0 = i0.astype(int) % Lp; j0 = j0.astype(int) % Lp; i1 = (i0 + 1) % Lp; j1 = (j0 + 1) % Lp; Q = Af[L - 1]
        J += (Q[i0 * Lp + j0] * (1 - fa) + Q[i1 * Lp + j0] * fa) * (1 - fb) + (Q[i0 * Lp + j1] * (1 - fa) + Q[i1 * Lp + j1] * fa) * fb
    i, j = np.unravel_index(np.argmax(J), J.shape); u, v = us[i], us[j]
    if 0 < i < len(us) - 1 and 0 < j < len(us) - 1:
        c = J[i - 1:i + 2, j - 1:j + 2]; gx = (c[2, 1] - c[0, 1]) / 2; gy = (c[1, 2] - c[1, 0]) / 2
        hxx = c[2, 1] - 2 * c[1, 1] + c[0, 1]; hyy = c[1, 2] - 2 * c[1, 1] + c[1, 0]; hxy = (c[2, 2] - c[2, 0] - c[0, 2] + c[0, 0]) / 4
        Hm = np.array([[hxx, hxy], [hxy, hyy]])
        if np.all(np.linalg.eigvalsh(Hm) < 0):
            s = np.clip(-np.linalg.solve(Hm, [gx, gy]), -1, 1); u += s[0] * dv; v += s[1] * dv
    return u, v
def splat_img(a, b, w, lay, nl, n, sig, R):
    ia = np.floor(a).astype(int); ib = np.floor(b).astype(int); fa = a - ia; fb = b - ib
    ok = (ia >= R) & (ib >= R) & (ia < n - R) & (ib < n - R) & (w > 0)
    ia, ib, fa, fb, w, lay = ia[ok], ib[ok], fa[ok], fb[ok], w[ok], lay[ok]
    off = np.arange(-R + 1, R + 1)
    gx = np.exp(-0.5 * ((off[None, :] - fa[:, None]) / sig) ** 2) * w[:, None]; gy = np.exp(-0.5 * ((off[None, :] - fb[:, None]) / sig) ** 2)
    base = lay * (n * n) + ib * n + ia
    idx = (base[:, None, None] + off[None, :, None] * n + off[None, None, :]).ravel()
    return np.bincount(idx, (gy[:, :, None] * gx[:, None, :]).ravel(), nl * n * n).reshape(nl, n, n)
def window(X, Y, r, typ):
    if typ == "gauss": return np.exp(-0.5 * (X * X + Y * Y) / r ** 2)
    if typ == "hann":
        s = np.clip(np.abs(X) / r, 0, 1); q = np.clip(np.abs(Y) / r, 0, 1); return (0.5 + 0.5 * np.cos(np.pi * s)) * (0.5 + 0.5 * np.cos(np.pi * q))
    if typ == "flat":  # flat to r/2 then cosine to r
        def f(z):
            s = np.clip((np.abs(z) - r / 2) / (r / 2), 0, 1); return 0.5 + 0.5 * np.cos(np.pi * s)
        return f(X) * f(Y)
def fine(x, y, t, p, u, v, B, sig, n, rw, wtype, outer, newt, fmax, R):
    k = _sel(t, fmax); x, y, t, p = x[k], y[k], t[k], p[k]
    db = T / B; kb = np.clip(((t + T / 2) / db).astype(int), 0, B - 1)
    lay = kb * 2 + (p > 0); ky = 2 * np.pi * np.fft.fftfreq(n)[:, None]; kx = 2 * np.pi * np.fft.rfftfreq(n)[None, :]
    wgt = np.where(kx == 0, 1.0, 2.0) * np.ones_like(ky)
    tk = (np.arange(B) + 0.5) * db - T / 2; ax = 1j * kx; ay = 1j * ky
    for _ in range(outer):
        X = x - u * t; Y = y - v * t; w = window(X, Y, rw, wtype)
        I = splat_img(X + n / 2, Y + n / 2, w, lay, 2 * B, n, sig, R).reshape(B, 2, n, n)
        S = np.fft.rfft2(I)
        du = np.zeros(2)
        for it in range(newt):
            ph = np.exp(1j * (kx[None] * du[0] + ky[None] * du[1]) * tk[:, None, None])[:, None]
            Sk = S * ph; Z = Sk.sum(0); Zt = np.tensordot(tk, Sk, (0, 0)); Ztt = np.tensordot(tk * tk, Sk, (0, 0))
            cz = np.conj(Z) * wgt; a1 = cz * Zt; a2 = cz * Ztt; b2 = np.abs(Zt) ** 2 * wgt
            g = 2 * np.array([np.sum(np.real(ax * a1)), np.sum(np.real(ay * a1))])
            huu = 2 * np.sum(kx * kx * (b2 - np.real(a2))); hvv = 2 * np.sum(ky * ky * (b2 - np.real(a2))); huv = 2 * np.sum(kx * ky * (b2 - np.real(a2)))
            Hm = np.array([[huu, huv], [huv, hvv]]); lam, Vec = np.linalg.eigh(Hm)
            lam = -np.maximum(np.abs(lam), 1e-9 * np.abs(lam).max() + 1e-300)
            s = -(Vec @ ((Vec.T @ g) / lam)); nr = np.hypot(*s); cap = 0.5 * sig / (T / 2)
            if nr > cap: s *= cap / nr
            du = du + s
            if nr < 0.02: break
        u += du[0]; v += du[1]
        if np.hypot(*du) < 0.5: break
    return u, v
def estimate(x, y, t, p, **kw):
    if len(t) < 10: return 0.0, 0.0
    q = dict(P); q.update(kw)
    u, v = coarse(x, y, t, p, q["cB"], q["csig"], q["cvmax"], q["cdv"], q["cM"], q["cn"])
    u, v = fine(x, y, t, p, u, v, q["fB"], q["fsig"], q["fn"], q["rw"], q["wtype"], q["outer"], q["newt"], q["fmax"], q["R"])
    return float(u), float(v)
