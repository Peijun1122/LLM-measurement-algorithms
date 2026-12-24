"""Label-free judge for radial-velocity programs. Usage:  py judge_tool.py PROGRAM.py [PROGRAM2.py ...]
Each file must define estimate(A, B, T) -> velocity in m/s. Prints the judged error (m/s, lower is better) and its parts; appends to history.csv.
 response : the star's part of the second spectrum is moved by a known velocity (19 to 27 km/s, and part of that), the atmosphere's lines stay; the answer must change by exactly that
 split    : two random halves of the star's lines must give the same answer"""
import sys, os, time, hashlib, csv, numpy as np; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "lib")); import judge_star as J
from concurrent.futures import ProcessPoolExecutor
def pairs(Z, idx): return [tuple(Z[k][i].astype(float) for k in "ABT") for i in idx]
def _part(a): path, idx = a; Z = np.load(os.path.join(HERE, "windows_dev.npz")); f = J.load(path); return idx, [J.exam(f, e, v, m, int(q)) for e, v, m, q in zip(pairs(Z, idx), Z["V"][idx], Z["vmax"][idx], Z["q"][idx])]
if __name__ == "__main__":
    Z = np.load(os.path.join(HERE, "windows_dev.npz")); V, g = Z["V"], Z["g"]; n = len(V); E5 = pairs(Z, range(0, n, 54)); tel = np.array([(J.c(t) < .995).mean() for t in Z["T"]]); con = np.array([1 - np.percentile(J.c(a) / J.env(a.astype(float))[J.PAD:J.PAD + J.N], 10) for a in Z["A"]])
    G = {s: g == s for s in np.unique(g)}; G.update({"with atmosphere lines (>5% of pixels)": tel > .05, "without": tel <= .05, "few or shallow lines": con < np.percentile(con, 25), "slower than 10 km/s": np.abs(V) < 1e4, "faster than 30 km/s": np.abs(V) > 3e4})
    with ProcessPoolExecutor(int(os.environ.get("JUDGE_WORKERS", "6"))) as ex:
        for path in sys.argv[1:]:
            path = os.path.abspath(path); f = J.load(path); J.call(f, J.whole(E5[0])); t0 = time.time(); [J.call(f, J.whole(e)) for e in E5 for _ in (0, 1)]; ms = (time.time() - t0) * 1000 / (2 * len(E5)); X = np.full((n, 5), np.nan)
            for idx, r in ex.map(_part, [(path, np.arange(n)[k::12]) for k in range(12)]): X[idx] = r
            S = J.scores(X, V); j, p, s = S["judge 11"], S["push only"], S["split only"]; rms = lambda a: float(np.sqrt(np.mean(a ** 2)))
            print(f"\n{os.path.basename(path)}: JUDGED ERROR {j.mean():.2f} m/s   ({ms:.1f} ms per call, failed calls {int(np.isnan(X[:, 0]).sum())}, {n} windows; an error counts at most {J.CAP:.0f})\n   {'windows':38s} judged  median   response  split")
            for k, v in G.items(): print(f"   {k:38s} {j[v].mean():6.1f}  {np.median(j[v]):6.1f}    {rms(p[v]):6.1f}  {rms(s[v]):6.1f}   ({int(v.sum())})")
            w = np.argsort(j)[-6:][::-1]; print("   worst windows (index: judged):", ", ".join(f"{i}: {j[i]:.0f}" for i in w)); h = os.path.join(HERE, "history.csv"); new = not os.path.exists(h); o = open(h, "a", newline=""); csv.writer(o).writerows(([["time", "data", "file", "sha256", "judged", "ms"]] if new else []) + [[time.strftime("%Y-%m-%d %H:%M:%S"), "windows_dev.npz", os.path.basename(path), hashlib.sha256(open(path, "rb").read()).hexdigest()[:12], f"{j.mean():.2f}", f"{ms:.1f}"]]); o.close(); sys.stdout.flush()
