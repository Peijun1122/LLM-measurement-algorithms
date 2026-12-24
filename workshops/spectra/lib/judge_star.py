"""Judge 11 in one dimension, for pairs of stellar spectra E = (A, B, T): the same star on two nights, T the lines of the Earth's atmosphere found in the unlabelled season. No Earth velocity is used here.

 1 push the star     the second spectrum's stellar part is moved by a known velocity, the atmosphere stays; the answer must change by exactly that       response error
 3 split             two random halves of the star's lines must agree                                                                                        random error
 (2, pushing only the surroundings, does not exist here: a star has one velocity along the line of sight.)
 Unit of motion: 8 km/s, the width of a stellar line, so that pushes of 2.4 to 3.4 units and speeds up to 7 units are the same numbers as in the other two fields.
 error^2 = (M - 1)^2 v^2 averaged over a push towards rest and one the other way + nonlinearity + split^2 / 4,  v is the panel median."""
import os, sys, importlib.util as iu, numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import percentile_filter, gaussian_filter1d
N, PAD, STEP, U = 1024, 128, 800., 8000.; W = N + 2 * PAD; CAP = 400.
def load(p): s = iu.spec_from_file_location("m" + str(abs(hash(p))), p); m = iu.module_from_spec(s); s.loader.exec_module(m); return m.estimate
def call(f, p):
    try: v = float(f(p[0].copy(), p[1].copy(), p[2].copy())); return v if np.isfinite(v) else np.nan
    except Exception: return np.nan
c = lambda S: S[PAD:PAD + N]
def env(S): return np.maximum(gaussian_filter1d(percentile_filter(S, 95, 301, mode="nearest"), 100, mode="nearest"), 1e-6)
def shift(S, d):                                             # exact shift of a band-limited signal; the straight line between the two ends is taken out first
    n = len(S); x = np.arange(n); a, b = S[:8].mean(), S[-8:].mean(); L = lambda x: a + (b - a) * x / (n - 1); return np.fft.irfft(np.fft.rfft(S - L(x)) * np.exp(-2j * np.pi * np.fft.rfftfreq(n) * d), n) + L(x - d)
def star(E, v):                                              # the second spectrum without the atmosphere; where the atmosphere is nearly opaque the star is taken from the first night
    A, B, T = E; bad = T < .5; S = B / np.maximum(T, .5)
    if not bad.any(): return S
    x = np.arange(W); g = ~bad; a = np.interp(x, x[g], (A / np.maximum(T, .5))[g]); r = env(S) / env(a); F = np.interp(x - v / STEP, x, a / env(a)) * env(S); return np.where(bad, F, S)
def whole(E): return c(E[0]), c(E[1]), c(E[2])
def push(E, d, v): return c(E[0]), c(shift(star(E, v), d / STEP) * E[2]), c(E[2])
def halves(E, v, q):
    A, B, T = E; x = np.arange(W); k = np.random.default_rng(q + 5).permutation(np.arange(40) % 2) > 0; h = np.hanning(11); h /= h.sum(); m = np.convolve(np.r_[[0.] * 5, k[(x // 64) % 40].astype(float), [0.] * 5], h, "valid"); mb = np.interp(x - v / STEP, x, m); CA, CB = env(A), env(B); return [(c(CA + u * (A - CA)), c(CB + w * (B - CB)), c(T)) for u, w in ((m, mb), (1 - m, 1 - mb))]
def pushes(v, vmax, r):                                      # towards rest, and the other way inside the speeds that occur; one part-size and one full-size push each
    s = -np.sign(v) if v else r.choice([-1., 1.]); w = abs(v); size = lambda: r.uniform(2.4, 3.4) * U; a = s * min(size(), w + vmax); b = -s * min(size(), max(vmax - w, .7 * U)); return [a * r.uniform(.35, .6), a, b * r.uniform(.35, .6), b]
def exam(f, E, vp, vmax, q):
    v = call(f, whole(E)); D = pushes(vp, vmax, np.random.default_rng(q + 77)); g = [call(f, push(E, d, vp)) - v for d in D]; h = [call(f, p) for p in halves(E, vp, q)]; return v, g[1] / D[1], g[3] / D[3], np.mean([(g[0] - g[1] * D[0] / D[1]) ** 2, (g[2] - g[3] * D[2] / D[3]) ** 2]), (h[0] - h[1]) ** 2 / 4
def _first(a): p, E = a; f = load(p); return [call(f, whole(e)) for e in E]
def _exam(a): p, E, V, vmax, Q = a; f = load(p); return [exam(f, e, v, vmax, q) for e, v, q in zip(E, V, Q)]
def run(paths, E, seeds, V=None, vmax=None, workers=6, chunks=6):
    I = np.array_split(np.arange(len(E)), chunks); job = [(p, i) for p in paths for i in I]; pick = lambda L, i: [L[k] for k in i]
    with ProcessPoolExecutor(workers) as ex:
        if V is None: R = list(ex.map(_first, [(p, pick(E, i)) for p, i in job])); V = np.nan_to_num(np.nanmedian([np.concatenate(R[k:k + chunks]) for k in range(0, len(R), chunks)], 0)); vmax = float(np.percentile(np.abs(V), 95))
        R = list(ex.map(_exam, [(p, pick(E, i), V[i], vmax, pick(seeds, i)) for p, i in job]))
    return np.array([np.concatenate(R[k:k + chunks]) for k in range(0, len(R), chunks)]), V, vmax
def scores(X, V, cap=CAP): z = lambda a: np.minimum(np.sqrt(np.nan_to_num(a, nan=cap ** 2)), cap); resp = ((X[..., 1] - 1) ** 2 + (X[..., 2] - 1) ** 2) / 2 * V ** 2 + X[..., 3]; return {"judge 11": z(resp + X[..., 4]), "push only": z(resp), "split only": z(X[..., 4])}
def mismatch(E, v):                                          # the usual check, for comparison only: how badly does the first spectrum, moved by the reported velocity, match the second (1 - correlation)
    if not np.isfinite(v): return 1.
    x = np.arange(W); a, b = E[0] / env(E[0]), E[1] / env(E[1]); P, Q = c(np.interp(x - np.clip(v / STEP, -120, 120), x, a)), c(b); P, Q = P - P.mean(), Q - Q.mean(); return 1 - float((P * Q).sum() / (np.sqrt((P * P).sum() * (Q * Q).sum()) + 1e-12))
