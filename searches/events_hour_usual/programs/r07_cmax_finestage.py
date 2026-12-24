import numpy as np
from scipy.ndimage import gaussian_filter
# r04 with a final precision stage: one more 3x3 level (step 1.5 px/s) on up to 5000 events with smoothing sigma 0.8.
# Contrast maximisation with pixel-area dither (fixed pseudo-random offset inside each pixel), separate warped images for the two polarities (contrast = sum of their variances).
# Starts: zero, half-window phase correlation, coarse grid on a 4x downsampled image; then 3x3 coarse-to-fine refinement, with a parabolic sub-step at the end.
def _con(x, y, t, q, U, V, s, N=96, f=1.0, w=None):
    K = len(U); U = np.asarray(U, float)[:, None]; V = np.asarray(V, float)[:, None]
    a = (x[None] - U * t[None]) * f + N / 2; b = (y[None] - V * t[None]) * f + N / 2; i = np.floor(a); j = np.floor(b); fa = a - i; fb = b - j
    ok = (i >= 0) & (j >= 0) & (i < N - 1) & (j < N - 1); kk = (np.arange(K)[:, None] * 2 + q[None]) * (N * N) + j * N + i
    k = kk[ok].astype(np.int64); fa = fa[ok]; fb = fb[ok]; M = 2 * K * N * N
    if w is not None: W = np.broadcast_to(w[None], ok.shape)[ok]; fa0 = W
    else: W = 1.0
    I = np.bincount(k, W * (1 - fa) * (1 - fb), M) + np.bincount(k + 1, W * fa * (1 - fb), M) + np.bincount(k + N, W * (1 - fa) * fb, M) + np.bincount(k + N + 1, W * fa * fb, M)
    I = gaussian_filter(I.reshape(2 * K, N, N), (0, s, s), mode="constant", truncate=3.0); return I.reshape(K, -1).var(1)
def _phase(x, y, t):
    H = lambda k: np.histogram2d(y[k], x[k], bins=64, range=[[-32, 32], [-32, 32]])[0]
    w = np.outer(np.hanning(64), np.hanning(64)); A, B = H(t < 0) * w, H(t >= 0) * w
    F = np.fft.fft2(B) * np.conj(np.fft.fft2(A)); C = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
    j, i = np.unravel_index(C.argmax(), C.shape); j, i = (j + 32) % 64 - 32, (i + 32) % 64 - 32
    d = t[t >= 0].mean() - t[t < 0].mean() + 1e-9; return i / d, j / d
def estimate(x, y, t, p):
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float); q = (np.asarray(p) > 0).astype(np.int64)
    if t.size < 20: return 0.0, 0.0
    r = np.random.default_rng(12345); x = x + r.uniform(-0.5, 0.5, x.size); y = y + r.uniform(-0.5, 0.5, y.size)
    st = max(1, t.size // 1500); xs, ys, ts, qs = x[::st], y[::st], t[::st], q[::st]
    sc = max(1, t.size // 300); xc, yc, tc, qc = x[::sc], y[::sc], t[::sc], q[::sc]
    g = np.arange(-600, 601, 100.0); GU, GV = [a.ravel() for a in np.meshgrid(g, g)]
    c = _con(xc, yc, tc, qc, GU, GV, 0.7, 32, 0.25); k = int(np.argmax(c))
    cands = [(0.0, 0.0), (GU[k], GV[k])]
    try: cands.append(tuple(np.clip(_phase(x, y, t), -800, 800)))
    except Exception: pass
    U = np.array([a for a, b in cands]); V = np.array([b for a, b in cands])
    k = int(np.argmax(_con(xs, ys, ts, qs, U, V, 2.0))); u0, v0 = U[k], V[k]
    d = np.array([-1.0, 0.0, 1.0]); DU, DV = [a.ravel() for a in np.meshgrid(d, d)]
    for s, step in ((2.0, 24.0), (1.5, 8.0), (1.0, 3.0)):
        for _ in range(2):
            c = _con(xs, ys, ts, qs, u0 + step * DU, v0 + step * DV, s); k = int(np.argmax(c))
            u0, v0 = u0 + step * DU[k], v0 + step * DV[k]
            if k == 4: break
    st2 = max(1, t.size // 5000); xs, ys, ts, qs = x[::st2], y[::st2], t[::st2], q[::st2]; step = 1.5
    c = _con(xs, ys, ts, qs, u0 + step * DU, v0 + step * DV, 0.8); k = int(np.argmax(c)); u0, v0 = u0 + step * DU[k], v0 + step * DV[k]
    C = c.reshape(3, 3)
    if k == 4:
        du = 0.5 * (C[1, 0] - C[1, 2]) / (C[1, 0] - 2 * C[1, 1] + C[1, 2] - 1e-12); dv = 0.5 * (C[0, 1] - C[2, 1]) / (C[0, 1] - 2 * C[1, 1] + C[2, 1] - 1e-12)
        u0 += step * float(np.clip(du, -0.5, 0.5)); v0 += step * float(np.clip(dv, -0.5, 0.5))
    return float(u0), float(v0)
