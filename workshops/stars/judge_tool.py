"""Label-free judge for crowded-field photometry, third version. Usage:  py judge_tool.py PROGRAM.py [PROGRAM2.py ...]
Each file must define estimate(S, P, sd) -> light of the star at the centre of the 48x48 stamp. Prints the judged error as a fraction of the star's light (lower is better) and its parts; appends to history.csv.
 judged : a REAL star cut out of the same image, scaled to a known light, was laid on places of the same sky where no star is seen, found again by the same peak finder and cut out like every other stamp.
          The answer must be exactly its light. Mean of |answer - light| / light over four places per star, each at most 1. It contains everything: neighbours, noise, the place of the star within the stamp, its true shape
 bias   : median of (answer - light) / light on the same stamps
 push   : a real star is added to, or taken from, the star in the window; the answer must change by exactly that (for information)
 split  : noise like the image's own is added once and subtracted once; the two answers must agree (for information)"""
import sys, os, time, hashlib, csv, numpy as np; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "lib")); import judge as J
from concurrent.futures import ProcessPoolExecutor
def part(a): path, idx = a; Z = np.load(os.path.join(HERE, "windows_dev.npz")); S, P, sd, g, V, q, F, D = (Z[k] for k in ("S", "P", "sd", "g", "V", "q", "F", "Z")); f = J.load(path); return idx, [J.exam(f, (S[i].astype(float), P[g[i]], sd[g[i]], F[i].astype(float), D[i].astype(float), V[i]), int(q[i])) for i in idx]
if __name__ == "__main__":
    Z = np.load(os.path.join(HERE, "windows_dev.npz")); V, g, sd, S0, ok = Z["V"], Z["g"], Z["sd"], Z["S"], np.isfinite(Z["F"][:, :, 0, 0]); n = len(V); con = np.array([np.percentile(s[8:56, 8:56], 60) - np.percentile(s[8:56, 8:56], 10) for s in S0]) / V; G = {f"cluster {k + 1}": g == k for k in np.unique(g)}; G.update({"bright stars": V > np.percentile(V, 66), "faint stars": V < np.percentile(V, 33), "most crowded third": con > np.percentile(con, 66), "least crowded third": con < np.percentile(con, 33)})
    with ProcessPoolExecutor(int(os.environ.get("JUDGE_WORKERS", "6"))) as ex:
        for path in sys.argv[1:]:
            path = os.path.abspath(path); f = J.load(path); E5 = [(S0[i].astype(float), Z["P"][g[i]], sd[g[i]]) for i in range(0, n, n // 6)]; J.call(f, *E5[0]); t0 = time.time(); [J.call(f, *e) for e in E5]; ms = (time.time() - t0) * 1000 / len(E5); X = np.full((n, 7), np.nan)
            for idx, r in ex.map(part, [(path, np.arange(n)[k::18]) for k in range(18)]): X[idx] = r
            S = J.scores(X[None], ok); j, pu, sp = (S[k][0] for k in ("judge 3", "push only", "split only")); L = np.where(ok, X[:, 1:5], np.nan); print(f"\n{os.path.basename(path)}: JUDGED ERROR {j.mean():.4f}   ({ms:.1f} ms per call, failed calls {int(np.isnan(X[:, 0]).sum())}, {n} windows; fractions of the star's light, at most 1 each)\n   {'windows':26s} judged  median    bias     push   split")
            for k, v in G.items(): print(f"   {k:26s} {j[v].mean():.3f}   {np.median(j[v]):.3f}   {np.nanmedian(L[v]):+.3f}   {pu[v].mean():.3f}   {sp[v].mean():.3f}   ({int(v.sum())})")
            w = np.argsort(-j)[:6]; print("   worst windows (index: judged):", ", ".join(f"{i}: {j[i]:.2f}" for i in w)); h = os.path.join(HERE, "history.csv"); new = not os.path.exists(h); o = open(h, "a", newline=""); csv.writer(o).writerows(([["time", "data", "file", "sha256", "judged", "ms"]] if new else []) + [[time.strftime("%Y-%m-%d %H:%M:%S"), "windows_dev.npz", os.path.basename(path), hashlib.sha256(open(path, "rb").read()).hexdigest()[:12], f"{j.mean():.4f}", f"{ms:.1f}"]]); o.close(); sys.stdout.flush()
