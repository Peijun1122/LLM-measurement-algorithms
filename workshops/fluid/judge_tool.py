"""Label-free judge. Usage:  py judge_tool.py FILE.py [FILE2.py ...]
Each file must define estimate(A, B, G) -> (u, v), the displacement at the centre of a 128x128 window. Prints the judged error (pixels, lower is better) and its parts, and appends to history.csv.
 response : everything that moves with the flow in the second image is pushed by a known amount (inside the speeds of the recording); the answer must follow exactly   split : two random halves of the particles must agree
 leak     : only the surroundings of the central 24x24 pixels are pushed; the answer must not move
The same known motion is made in three ways (two kinds of interpolation, and whole pixels without any); the judged error of a program is its WORST of the three."""
import sys, os, time, hashlib, csv, numpy as np; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "lib")); import core, wide
from concurrent.futures import ProcessPoolExecutor; from scipy.ndimage import shift as nshift
GROUPS = {"unsteady jet (strong vortices)": ("F001", "F005"), "turbulent jet (dense, mild gradients)": ("H015", "H016", "H017"), "jet exit, many particles": ("B008", "B009", "B010"), "jet exit, few particles": ("B011", "B012"), "jet exit, lens aperture varied": ("B013", "B014", "B015", "B016")}; WAYS = ("way 1", "way 2", "way 3"); CAP = 2.; Z = None
def zz():
    global Z
    if Z is None: z = np.load(os.path.join(HERE, "windows_dev.npz")); Z = {k: z[k] for k in z.files}
    return Z
def move(A, d, w): return np.roll(A, (int(d[1]), int(d[0])), (0, 1)) if w == 2 else wide.shift(A, d) if w == 0 else nshift(A, (d[1], d[0]), order=3, mode="nearest")
def pushes(v, vmax, r, w):
    D = core.pushes(v, vmax, r)
    if w < 2: return D
    out = []
    for d in D: q = np.round(d); out.append(q if q.any() else np.sign(d) * (np.abs(d) == np.abs(d).max()))
    if abs(out[1][0] * out[3][1] - out[1][1] * out[3][0]) < .5: out[3] = np.array([-out[1][1], out[1][0]]) / max(1, np.hypot(*out[1])); out[3] = np.round(out[3]) if np.round(out[3]).any() else np.array([0., 1.])
    return out
def exam(f, E, vp, vmax, dif, q):                            # (ways, parts): mean squared response error, leak, split
    A, B, F, G = E; c = wide.c; v = wide.call(f, wide.whole(E)); n0 = np.nan_to_num(v); out = []; h = [wide.call(f, p) for p in wide.halves(E, n0, q)]; s = np.sum((h[0] - h[1]) ** 2) / 4
    for w in range(3):
        res, leak = [], []
        for d in pushes(vp, vmax, np.random.default_rng(q + 77), w): P = move(B - F, d, w) + F; n = np.hypot(*d); g = wide.call(f, (c(A), c(P), c(G))) - v; l = wide.call(f, (c(A), c(np.where(wide._mid(n0)[1], B, P)), c(G))) - v; res.append(np.sum((g - d) ** 2) / n ** 2 * np.sum(vp ** 2)); leak.append(np.sum(l ** 2) / n ** 2 * np.sum(dif ** 2))
        out.append((np.mean(res), np.mean(leak), s))
    return out
def part(a): path, idx = a; z = zz(); f = wide.load(path); return idx, np.array([exam(f, tuple(z[k][i].astype(float) for k in "ABFG"), z["V"][i], float(z["vmax"][i]), z["dif"][i], int(z["q"][i])) for i in idx])
if __name__ == "__main__":
    z = zz(); g, names = z["g"], [str(x) for x in z["names"]]; n = len(g); lab = np.array([names[i] for i in g]); z1 = lambda a: np.minimum(np.sqrt(np.nan_to_num(a, nan=CAP ** 2)), CAP); rms = lambda a: float(np.sqrt(np.mean(np.minimum(np.nan_to_num(a, nan=4.), 4.))))
    with ProcessPoolExecutor(int(os.environ.get("JUDGE_WORKERS", "4"))) as ex:
        for path in sys.argv[1:]:
            path = os.path.abspath(path); f = wide.load(path); E5 = [tuple(z[k][i].astype(float) for k in "ABFG") for i in range(0, n, n // 6)]; wide.call(f, wide.whole(E5[0])); t0 = time.time(); [wide.call(f, wide.whole(e)) for e in E5]; ms = (time.time() - t0) * 1000 / len(E5); X = np.full((n, 3, 3), np.nan)
            for idx, r in ex.map(part, [(path, np.arange(n)[k::24]) for k in range(24)]): X[idx] = r
            S = z1(X.sum(2)); T = np.array([np.mean([S[lab == c, w].mean() for c in names]) for w in range(3)]); w = int(T.argmax()); tot = T[w]
            print(f"\n{os.path.basename(path)}: JUDGED ERROR {tot:.4f} px   (worst of the three ways: {', '.join(f'{a} {b:.4f}' for a, b in zip(WAYS, T))}; {ms:.1f} ms per call, failed calls {int(np.isnan(X[:, 0, 0]).sum())} of {n})\n   {'recordings':40s} " + "   ".join(WAYS) + "   response  split   leak   (parts for the worst way)")
            for k, cs in GROUPS.items(): v = np.isin(lab, cs); print(f"   {k:40s} " + "   ".join(f"{np.mean([S[lab == c, q].mean() for c in cs]):.3f}" for q in range(3)) + f"   {rms(X[v, w, 0]):.3f}     {rms(X[v, w, 2]):.3f}   {rms(X[v, w, 1]):.3f}")
            print("   single recordings:", "  ".join(f"{c} {S[lab == c, w].mean():.3f}" for c in names)); h = os.path.join(HERE, "history.csv"); new = not os.path.exists(h); o = open(h, "a", newline=""); csv.writer(o).writerows(([["time", "data", "file", "sha256", "judged", "ms"]] if new else []) + [[time.strftime("%Y-%m-%d %H:%M:%S"), "windows_dev.npz", os.path.basename(path), hashlib.sha256(open(path, "rb").read()).hexdigest()[:12], f"{tot:.4f}", f"{ms:.1f}"]]); o.close(); sys.stdout.flush()
