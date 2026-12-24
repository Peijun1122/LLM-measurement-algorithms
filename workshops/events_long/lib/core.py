"""Judge 11: one exam for a local velocity in any recording that can be pushed by a known motion. Units: pixels per window. No labels anywhere.

 A program f reads a recording E and reports the velocity at the centre. Known truth: a world at rest has velocity zero; a known push carries that truth to every speed.
 1 push everything        the answer must grow by exactly the push          response error
 2 push the surroundings  the answer at the centre must not move            leak
 3 split                  two random halves of the world must agree         random error
 The instrument's own pattern never moves. Pushes stay inside the speeds that the recording itself contains: one towards rest, one that only turns the direction of motion. Sizes are random.
 error^2 = |(M - I) v|^2 averaged over directions + nonlinearity + |L (surroundings - centre)|^2 + split^2 / 4,  v and the difference are panel medians, the latter with its own noise removed."""
import os, sys, importlib, numpy as np
from concurrent.futures import ProcessPoolExecutor
def pushes(v, vmax, r):
    w = float(np.hypot(*v)); size = lambda: r.uniform(2.4, 3.4)
    if w > 1.2:
        u = v / w; a = -min(size(), w + vmax) * u; th = 2 * np.arcsin(min(size() / (2 * w), np.sin(np.pi / 4))) * r.choice([-1, 1]); c, s = np.cos(th), np.sin(th); b = np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]]) - v
    else: g = r.uniform(0, 2 * np.pi); k = [min(size(), max(vmax - w, .7)) for _ in (0, 1)]; a, b = k[0] * np.array([np.cos(g), np.sin(g)]), k[1] * np.array([-np.sin(g), np.cos(g)]) * r.choice([-1, 1])
    return [a * r.uniform(.35, .6), a, b * r.uniform(.35, .6), b]
def exam(f, ad, E, vp, vmax, q):
    r = np.random.default_rng(q + 77); v = ad.call(f, ad.whole(E)); D = pushes(vp, vmax, r); res = []; w = np.nan_to_num(v)
    for out in (False, True):
        g = [ad.call(f, ad.push(E, d, w, out, q + i)) - v for i, d in enumerate(D)]; B = np.stack([D[1], D[3]], 1); M = np.stack([g[1], g[3]], 1) @ np.linalg.inv(B); nl = np.mean([np.sum((g[2 * k] - g[2 * k + 1] * np.hypot(*D[2 * k]) / np.hypot(*D[2 * k + 1])) ** 2) for k in (0, 1)]); res += [*M.ravel(), nl]
    h = [ad.call(f, p) for p in ad.halves(E, w, q)]; return (*v, *res, np.sum((h[0] - h[1]) ** 2) / 4, *ad.call(f, ad.part(E, w, True)), *ad.call(f, ad.part(E, w, False)))
def adapter(n):                                              # 'images' or 'events'; names travel between processes, modules do not
    h = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, h) if h not in sys.path else None; return importlib.import_module(n)
def _first(a): n, path, W = a; ad = adapter(n); f = ad.load(path); return np.array([ad.call(f, ad.whole(E)) for E in W])
def _exam(a): n, path, W, VP, vmax, Q = a; ad = adapter(n); f = ad.load(path); return np.array([exam(f, ad, E, v, vmax, q) for E, v, q in zip(W, VP, Q)])
def run(ad, paths, W, seeds, VP=None, vmax=None, workers=8, chunks=6):
    n = len(W); I = [c for c in np.array_split(np.arange(n), min(chunks, n)) if len(c)]; pick = lambda L, c: [L[i] for i in c]
    with ProcessPoolExecutor(workers) as ex:
        job = [(p, c) for p in paths for c in I]
        if VP is None:
            V = {p: np.zeros((n, 2)) for p in paths}
            for (p, c), v in zip(job, ex.map(_first, [(ad, p, pick(W, c)) for p, c in job])): V[p][c] = v
            VP = np.nan_to_num(np.nanmedian(np.stack(list(V.values())), 0)); vmax = float(np.percentile(np.hypot(*VP.T), 95))
        X = {p: np.full((n, 17), np.nan) for p in paths}
        for (p, c), x in zip(job, ex.map(_exam, [(ad, p, pick(W, c), VP[c], vmax, pick(seeds, c)) for p, c in job])): X[p][c] = x
    return np.stack([X[p] for p in paths]), VP, vmax
def difference(X): d = np.nanmedian(X[..., 15:17], 0) - np.nanmedian(X[..., 13:15], 0); s2 = (4 + 4 / 3) * np.nanmedian(X[..., 12], 0); return d * np.maximum(0, 1 - s2 / np.maximum(np.sum(d ** 2, 1), 1e-12))[:, None]
def scores(X, VP, cap, dif=None):
    dif = difference(X) if dif is None else dif; n = X.shape[:2]; M, L = X[..., 2:6].reshape(*n, 2, 2), X[..., 7:11].reshape(*n, 2, 2); S2 = np.sum(VP ** 2, 1); resp = np.sum((M - np.eye(2)) ** 2, (-1, -2)) / 2 * S2 + X[..., 6]; leak = np.sum(np.einsum("pwij,wj->pwi", L, dif) ** 2, -1); z = lambda a: np.minimum(np.sqrt(np.nan_to_num(a, nan=cap ** 2)), cap); sp = X[..., 12]
    return {"judge 11": z(resp + leak + sp), "no surroundings": z(resp + sp), "push only": z(resp), "split only": z(sp)}
