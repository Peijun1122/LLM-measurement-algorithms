"""Shared errors of the programs, and what label-free estimators see, from the stored errors of all programs.
   champions   the program with the lowest reading of every search (group of programs written together); correlation of their errors over windows, share of the squared error common to them
   estimators  per program: distance to the consensus (agreement), three-cornered hat = triple collocation (independent errors), mismatch alone (invariance), two halves alone (self-consistency), null reading; ratio to the true error, rank, programs within a factor of 1.5 and 2
   windows     relative scatter of the mean reading over 100 windows drawn at random
        python null_reading/shared_errors.py  -> null_reading/figures/data/ml/label_free.json, champions.npz"""
import os, json
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import numpy as np
from scipy.stats import spearmanr
H = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(H, "data")
CAP = dict(fluid=2., spectra=400., stars=1., sugar=1., stereo=4., voice=12.)
def model(f, s, name): return ("DeepSeek" if "deepseek" in s else "Claude") if f in ("fluid", "spectra", "stars") else "simple" if s == "ordinary" else "Claude" if f == "sugar" else "DeepSeek"
def load(f):
    """signed errors e [program, window, part], zero as right answer, group of every program, its name; stars as relative flux"""
    Z = np.load(os.path.join(REPO, f"{f}.npz")); e = np.load(os.path.join(REPO, "errors.npz"))[f].astype(float); return e, np.zeros(e.shape[1:]), np.array([str(q) for q in Z["search"]]), np.array([str(q) for q in Z["program"]])
def clip(e, c): n = np.linalg.norm(e, axis=-1, keepdims=True); return np.where(np.isfinite(n), np.nan_to_num(e) * np.minimum(1, c / np.maximum(np.nan_to_num(n), 1e-12)), 0.)          # a missing answer gets length zero here and is handled where it is used
def pairs(X, M, S):
    """correlation (mean product over the root mean squares, not centred) of the rows of X, and its medians over all pairs, pairs of two language models and pairs of one"""
    G = np.einsum("ikd,jkd->ij", X, X) / X.shape[1]; C = G / np.sqrt(np.outer(np.diag(G), np.diag(G))); i, j = np.triu_indices(len(X), 1); c = C[i, j]; llm = (M[i] != "simple") & (M[j] != "simple"); two, one = llm & (M[i] != M[j]), llm & (M[i] == M[j]); f = lambda k: dict(median=round(float(np.median(c[k])), 3), low=round(float(c[k].min()), 3), high=round(float(c[k].max()), 3), pairs=int(k.sum()), negative=int((c[k] < 0).sum())); return C, {k: f(m) for k, m in (("all", np.ones(len(c), bool)), ("two_models", two), ("one_model", one)) if m.any()}
q3 = lambda x: [round(float(np.quantile(x, z)), 3) for z in (.05, .5, .95)]
def unlabelled(f, ch, c):
    """errors that contain no reference value: the mismatch before and after the known change, or the error on recorded stars of known flux"""
    Z = np.load(os.path.join(REPO, "errors.npz"))
    if f + "_mismatch" in Z.files: return clip(Z[f + "_mismatch"][ch].astype(float), c)
    if f + "_known" in Z.files: return np.nan_to_num(np.clip(Z[f + "_known"][ch].astype(float), -c, c))
def main():
    out, keep = {}, {}
    for f, c in CAP.items():
        a, v, S, Q = load(f); D = np.load(os.path.join(REPO, f"{f}.npz")); t = D["error"].mean(1); n = np.minimum(np.nan_to_num(np.linalg.norm(a - v[None], axis=-1), nan=c), c); assert np.allclose(n, D["error"], rtol=1e-3, atol=1e-5), f
        R = [D[k].mean(1) for k in ("reading_1", "reading_2") if k in D.files]; M = np.array([model(f, s, q) for s, q in zip(S, Q)]); E = clip(a - v[None], c)
        ch = sorted((np.flatnonzero(S == s)[np.argmin(R[0][S == s])] for s in np.unique(S)), key=lambda i: t[i]); ch = np.array(ch); X = E[ch]; C, stat = pairs(X, M[ch], S[ch])
        miss = float((~np.isfinite(a[ch]).all(-1)).mean()); o = dict(programs=len(a), windows=a.shape[1], groups=len(ch), champions=[dict(search=str(S[i]), model=str(M[i]), program=str(Q[i]), error=round(float(t[i]), 4), reading=round(float(R[0][i]), 4)) for i in ch], error_correlation=stat, missing_share_of_champions=round(miss, 4))
        free = unlabelled(f, ch, c)
        if free is not None: o["correlation_without_references"] = pairs(free, M[ch], S[ch])[1]
        keep[f"{f}_corr"], keep[f"{f}_model"], keep[f"{f}_search"], keep[f"{f}_error"] = C, M[ch], S[ch], t[ch]; keep[f"{f}_errors"] = X.astype(np.float32)
        rng = np.random.default_rng(0); Y = clip(a - np.nanmedian(a, 0)[None], c); T = np.zeros(len(a)); has = np.isfinite(a).all(-1)          # a missing answer of program i counts as the largest error, windows without an answer of j or l are left out
        for i in range(len(a)):
            o_ = np.flatnonzero(S != S[i]); z = []
            while len(z) < 300:
                j, l = rng.choice(o_, 2, replace=False)
                if S[j] == S[l]: continue
                m = has[j] & has[l]
                if m.sum() >= 20: z.append(float(np.where(has[i][m], ((Y[i] - Y[j]) * (Y[i] - Y[l])).sum(-1)[m], c * c).mean()))
            T[i] = np.sqrt(max(np.median(z), 0))
        rms = np.sqrt((n ** 2).mean(1)); L, inside = {}, {}
        def add(name, x, y): inside[name] = np.array([(x / y > 1 / q) & (x / y < q) for q in (1.5, 2)]); L[name] = dict(ratio=q3(x / y), rank=round(float(spearmanr(x, y)[0]), 3), within_15=int(((x / y > 1 / 1.5) & (x / y < 1.5)).sum()), within_2=int(((x / y > .5) & (x / y < 2)).sum()))
        T = np.minimum(T, c); add("agreement", D["consensus"].mean(1), t); add("independent errors", T, rms)
        for z in range(len(R)):
            p = D[f"parts_{z + 1}"].mean(2) if f"parts_{z + 1}" in D.files else None
            if p is not None: add(f"invariance {z + 1}", p[0], t); add(f"two halves {z + 1}", p[1], t)
            add(f"reading {z + 1}", R[z], t)
        u = D["usual"]; u = np.where(np.isfinite(u), u, np.nanmax(u)).mean(1); L["usual"] = dict(rank=round(float(spearmanr(u, t)[0]), 3)); o["estimators"] = L; o["both_tests"] = {k: [int(np.all([inside[q][z] for q in inside if q.startswith(k)], 0).sum()) for z in (0, 1)] for k in ("agreement", "independent errors", "invariance", "two halves", "reading") if any(q.startswith(k) for q in inside)}
        W = min(100, a.shape[1] // 2); r_ = D["reading_1"]; s = np.array([r_[:, rng.choice(a.shape[1], W, replace=False)].mean(1) for _ in range(500)]); o["scatter_100_windows"] = q3(s.std(0) / r_.mean(1)); r_ = D["error"]; o["windows_drawn"] = W
        b = np.argsort(R[0])[:max(5, round(len(t) / 10))]; o["best_tenth_agreement"] = round(float(np.median((D["consensus"].mean(1) / t)[b])), 3); o["best_tenth_independent"] = round(float(np.median((T / rms)[b])), 3); o["best_tenth_reading"] = round(float(np.median((R[0] / t)[b])), 3)
        out[f] = o; print("\n==", f); [print("  ", k, x) for k, x in o.items() if k != "champions"]; print("   ", [(x["search"], x["model"], x["error"]) for x in o["champions"]])
    five = ("fluid", "spectra", "stars", "sugar", "stereo"); print("\nfive measurements, all tests of a measurement within a factor of 1.5 and of 2:", {k: [sum(out[f]["both_tests"].get(k, [0, 0])[z] for f in five) for z in (0, 1)] for k in ("agreement", "independent errors", "invariance", "two halves", "reading")}, "of", sum(out[f]["programs"] for f in five))
    json.dump(out, open(os.path.join(H, "figures", "data", "ml", "label_free.json"), "w"), indent=1); np.savez_compressed(os.path.join(H, "figures", "data", "ml", "champions.npz"), **keep)
if __name__ == "__main__": main()
