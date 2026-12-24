import numpy as np
from scipy.ndimage import gaussian_filter
# Contrast maximisation with an affine flow field w(x) = (u, v) + A x about the patch centre (handles expansion/rotation from ego-motion), reporting (u, v) = flow at the centre.
# Pixel-area dither, separate images per polarity. Starts: zero, phase correlation, coarse translation grid; translation refinement, then alternating 3x3 searches over (A11, A22), (A12, A21) and (u, v).
def _con(x, y, t, q, P, s, N=96, f=1.0):
    P = np.atleast_2d(np.asarray(P, float)); K = len(P); c = lambda j: P[:, j][:, None]
    a = (x[None] - t[None] * (c(0) + c(2) * x[None] + c(3) * y[None])) * f + N / 2; b = (y[None] - t[None] * (c(1) + c(4) * x[None] + c(5) * y[None])) * f + N / 2
    i = np.floor(a); j = np.floor(b); fa = a - i; fb = b - j
    ok = (i >= 0) & (j >= 0) & (i < N - 1) & (j < N - 1); kk = (np.arange(K)[:, None] * 2 + q[None]) * (N * N) + j * N + i
    k = kk[ok].astype(np.int64); fa = fa[ok]; fb = fb[ok]; M = 2 * K * N * N
    I = np.bincount(k, (1 - fa) * (1 - fb), M) + np.bincount(k + 1, fa * (1 - fb), M) + np.bincount(k + N, (1 - fa) * fb, M) + np.bincount(k + N + 1, fa * fb, M)
    I = gaussian_filter(I.reshape(2 * K, N, N), (0, s, s), mode="constant", truncate=3.0); return I.reshape(K, -1).var(1)
def _phase(x, y, t):
    H = lambda k: np.histogram2d(y[k], x[k], bins=64, range=[[-32, 32], [-32, 32]])[0]
    w = np.outer(np.hanning(64), np.hanning(64)); A, B = H(t < 0) * w, H(t >= 0) * w
    F = np.fft.fft2(B) * np.conj(np.fft.fft2(A)); C = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
    j, i = np.unravel_index(C.argmax(), C.shape); j, i = (j + 32) % 64 - 32, (i + 32) % 64 - 32
    d = t[t >= 0].mean() - t[t < 0].mean() + 1e-9; return i / d, j / d
def _search(xs, ys, ts, qs, P, idx, step, s, iters=2):
    d = np.array([-1.0, 0.0, 1.0]); D1, D2 = [a.ravel() for a in np.meshgrid(d, d)]
    for _ in range(iters):
        C = np.repeat(P[None], 9, 0); C[:, idx[0]] += step * D1; C[:, idx[1]] += step * D2
        c = _con(xs, ys, ts, qs, C, s); k = int(np.argmax(c)); P = C[k]
        if k == 4: break
    return P, c, k
def estimate(x, y, t, p):
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float); q = (np.asarray(p) > 0).astype(np.int64)
    if t.size < 20: return 0.0, 0.0
    r = np.random.default_rng(12345); x = x + r.uniform(-0.5, 0.5, x.size); y = y + r.uniform(-0.5, 0.5, y.size)
    st = max(1, t.size // 1500); xs, ys, ts, qs = x[::st], y[::st], t[::st], q[::st]
    sc = max(1, t.size // 300); xc, yc, tc, qc = x[::sc], y[::sc], t[::sc], q[::sc]
    g = np.arange(-600, 601, 100.0); GU, GV = [a.ravel() for a in np.meshgrid(g, g)]; Z = np.zeros_like(GU)
    c = _con(xc, yc, tc, qc, np.stack([GU, GV, Z, Z, Z, Z], 1), 0.7, 32, 0.25); k = int(np.argmax(c))
    cands = [(0.0, 0.0), (GU[k], GV[k])]
    try: cands.append(tuple(np.clip(_phase(x, y, t), -800, 800)))
    except Exception: pass
    C = np.array([[a, b, 0, 0, 0, 0] for a, b in cands], float); P = C[int(np.argmax(_con(xs, ys, ts, qs, C, 2.0)))]
    for s, step in ((2.0, 24.0), (1.5, 8.0)): P, c, k = _search(xs, ys, ts, qs, P, (0, 1), step, s)
    for s, step, ast in ((1.5, 8.0, 4.0), (1.0, 3.0, 1.5), (1.0, 3.0, 0.6)):
        P, c, k = _search(xs, ys, ts, qs, P, (2, 5), ast, s, 1)
        P, c, k = _search(xs, ys, ts, qs, P, (3, 4), ast, s, 1)
        P, c, k = _search(xs, ys, ts, qs, P, (0, 1), step, s)
    P[2:] = np.clip(P[2:], -15, 15)
    return float(P[0]), float(P[1])
