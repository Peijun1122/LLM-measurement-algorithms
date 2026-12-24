"""Judge for an amount, third version: the light of the star at the centre of a crowded stamp. The known star is a REAL star of the same recording, not a model (the second version used the profile P and could not see errors
that come from stars not being shaped exactly like P). E = (S, P, sd, F, Z, q0): 64x64 stamp, star profile, noise per pixel, four stamps F in which a real star of light q0 was laid on an empty place of the same sky and found again by the
same peak finder, one real star Z (unit light, 25x25). Nothing here uses the Hubble catalogue.

 1 a world at rest, pushed   places without a star exist in the recording itself. With a real star of light q0 laid there, the answer must be exactly q0.      THE SCORE: mean over four places of |answer - q0| / q0, each at most 1
 2 push                      a real star is added to, or taken from, the star in the window; the answer must change by exactly that                             for information
 3 split                     noise of the same size and texture as the image's own is added once and subtracted once; the two answers must agree                 for information

Question 1 contains the others: it is the theorem itself (error = answer of a world at rest, pushed or not), asked on worlds at rest that the recording supplies."""
import os, sys, importlib.util as iu, numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import gaussian_filter
PAD, N = 8, 48; c = lambda S: S[PAD:PAD + N, PAD:PAD + N]
def load(p): s = iu.spec_from_file_location("f" + str(abs(hash(p))), p); m = iu.module_from_spec(s); s.loader.exec_module(m); return m.estimate
def call(f, S, P, sd):
    try:
        with np.errstate(all="ignore"): v = float(f(c(S).copy(), P.copy(), float(sd)))
        return v if np.isfinite(v) else np.nan
    except Exception: return np.nan
def star(P): Z = np.zeros((64, 64)); Z[20:45, 20:45] = P; return Z
def noise(sd, q): n = gaussian_filter(np.random.default_rng(q).normal(0, 1, (64, 64)), .6); return n / n.std() * sd
def exam(f, E, q):                                           # answer, four errors of question 1, rms error of question 2, half the difference in question 3; all but the first as a fraction of q0
    S, P, sd, F, Z, q0 = E; r = np.random.default_rng(q + 77); v = call(f, S, P, sd); L = [call(f, p, P, sd) / q0 - 1 if np.isfinite(p).all() else np.nan for p in F]; D = [-q0 * r.uniform(.5, .8), q0 * r.uniform(.5, .8)]; g = [(call(f, S + d * star(Z), P, sd) - v - d) / q0 for d in D]; n = noise(sd, q + 5); h = (call(f, S + n, P, sd) - call(f, S - n, P, sd)) / 2 / q0; return [v, *L, np.sqrt(np.mean(np.square(g))), abs(h)]
def _first(a): p, E = a; f = load(p); return [call(f, *e[:3]) for e in E]
def _exam(a): p, E, Q = a; f = load(p); return [exam(f, e, q) for e, q in zip(E, Q)]
def run(paths, E, seeds, workers=6, chunks=6):
    I = np.array_split(np.arange(len(E)), chunks); pick = lambda L, i: [L[k] for k in i]
    with ProcessPoolExecutor(workers) as ex: R = list(ex.map(_exam, [(p, pick(E, i), pick(seeds, i)) for p in paths for i in I]))
    return np.array([np.concatenate(R[k:k + chunks]) for k in range(0, len(R), chunks)])                                          # programs x windows x 7
def scores(X, F_ok=None):
    cap = lambda a: np.minimum(np.abs(np.nan_to_num(a, nan=1.)), 1.); L = cap(X[..., 1:5]); m = np.ones(L.shape[1:], bool) if F_ok is None else F_ok; L = (L * m).sum(-1) / np.maximum(m.sum(-1), 1); return {"judge 3": L, "push only": cap(X[..., 5]), "split only": cap(X[..., 6])}
def mismatch(E, v):                                          # the usual check: how much is left at the centre after the reported star is subtracted
    if not np.isfinite(v): return 1.
    S, P, sd = E[:3]; R = (S - v * star(P))[27:38, 27:38]; R = R - np.median(R); return float(np.sqrt(np.mean(R ** 2)) / max(abs(v) * P.max(), 1e-9))
