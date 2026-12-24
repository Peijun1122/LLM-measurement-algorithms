"""Label-free judge. Usage:  py judge_tool.py FILE.py [FILE2.py ...]
Each file must define estimate(x, y, t, p) -> (u, v), the image velocity at the centre of a 64x64 patch in pixels per second. Every event is moved back by the reported velocity; the score is the contrast (variance) of the picture of
all events without this correction divided by the contrast with it (the inverse of the flow warp loss, lower is better). Prints it per recording and appends to history.csv."""
import sys, os, time, hashlib, csv, importlib.util as iu, numpy as np; HERE = os.path.dirname(os.path.abspath(__file__))
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import percentile_filter, gaussian_filter1d
Z = None
def zz():
    global Z
    if Z is None: z = np.load(os.path.join(HERE, "windows_dev.npz")); Z = {k: z[k] for k in z.files}
    return Z
def load(p): s = iu.spec_from_file_location("m" + str(abs(hash(p))), p); m = iu.module_from_spec(s); s.loader.exec_module(m); return m.estimate
def call(f, a, n):                                           # n numbers back, nan if the program fails
    try:
        with np.errstate(all="ignore"): v = np.asarray(f(*[q.copy() if isinstance(q, np.ndarray) else q for q in a]), float).reshape(n)
        return v if np.isfinite(v).all() else np.full(n, np.nan)
    except Exception: return np.full(n, np.nan)
def corr(P, Q): P, Q = P - P.mean(), Q - Q.mean(); return float((P * Q).sum() / (np.sqrt((P * P).sum() * (Q * Q).sum()) + 1e-12))
def flow(i):                                                 # image pairs: move the second image back, compare the central 24x24 pixels
    z = zz(); A, B, G = (z[k][i].astype(float) for k in "ABG"); c = lambda M: M[16:144, 16:144]
    def score(v): k = np.fft.fftfreq(160); v = np.clip(v, -12, 12); Q = np.fft.ifft2(np.fft.fft2(B - G) * np.exp(2j * np.pi * (k[None] * v[0] + k[:, None] * v[1]))).real; return 1 - corr((A - G)[68:92, 68:92], Q[68:92, 68:92])
    return (c(A), c(B), c(G)), 2, score, 1.
def event(i):                                                # events: contrast of the picture of all events without and with the motion undone
    z = zz(); s = slice(z["off"][i], z["off"][i + 1]); x, y, t, p = (z[k][s].astype(float) for k in "xytp"); k = (np.abs(x) < 32) & (np.abs(y) < 32); x, y, t, p = x[k], y[k], t[k], p[k]; o = np.argsort(t, kind="stable"); x, y, t, p = x[o], y[o], t[o], p[o]
    def var(v): X, Y = np.round(x - v[0] * t + 32).astype(int), np.round(y - v[1] * t + 32).astype(int); k = (X >= 0) & (X < 64) & (Y >= 0) & (Y < 64); return np.bincount(Y[k] * 64 + X[k], minlength=4096).var()
    return (x, y, t, p), 2, lambda v: min(var((0., 0.)) / (var(v) + 1e-9), 5.), 5.
def star(i):                                                 # spectra: move the first one by the reported velocity, compare with the second
    z = zz(); A, B, T = (z[k][i].astype(float) for k in "ABT"); c = lambda S: S[128:1152]; env = lambda S: np.maximum(gaussian_filter1d(percentile_filter(S, 95, 301, mode="nearest"), 100, mode="nearest"), 1e-6); x = np.arange(1280); return (c(A), c(B), c(T)), 1, lambda v: 1 - corr(c(np.interp(x - np.clip(v[0] / 800., -120, 120), x, A / env(A))), c(B / env(B))), 1.
def field(i):                                                # star fields: subtract a star of the reported light, measure what is left at the centre
    z = zz(); S = z["S"][i].astype(float); P, sd = z["P"][z["g"][i]], float(z["sd"][z["g"][i]])
    def score(v): M = np.zeros((64, 64)); M[20:45, 20:45] = P; D = (S - v[0] * M)[27:38, 27:38]; D = D - np.median(D); return min(float(np.sqrt(np.mean(D ** 2)) / max(abs(v[0]) * P.max(), 1e-9)), 5.)
    return (S[8:56, 8:56], P, sd), 1, score, 5.
def kind(): z = zz(); return event if "off" in z else star if "T" in z else field if "S" in z else flow
def part(a):
    path, idx = a; K, f = kind(), load(path); out = []
    for i in idx: args, n, score, worst = K(i); v = call(f, args, n); out.append(score(v) if np.isfinite(v).all() else worst)
    return idx, np.array(out)
if __name__ == "__main__":
    z, K = zz(), kind(); g = z["g"]; n = len(g); names = [str(q) for q in z["names"]] if "names" in z else None; lab = np.array([names[q] for q in g]) if names else np.array([f"cluster {q + 1}" if K is field else str(q) for q in g]); G = {s: lab == s for s in dict.fromkeys(lab)}
    with ProcessPoolExecutor(int(os.environ.get("JUDGE_WORKERS", "3"))) as ex:
        for path in sys.argv[1:]:
            path = os.path.abspath(path); f = load(path); E = [K(i) for i in range(0, n, n // 6)][:6]; call(f, *E[0][:2]); t0 = time.time(); [call(f, *e[:2]) for e in E]; ms = (time.time() - t0) * 1000 / len(E); s = np.zeros(n)
            for idx, r in ex.map(part, [(path, np.arange(n)[k::12]) for k in range(12)]): s[idx] = r
            tot = np.mean([s[v].mean() for v in G.values()]); print(f"\n{os.path.basename(path)}: JUDGED MISMATCH {tot:.5f}   ({ms:.1f} ms per call, {n} windows, lower is better)"); [print(f"   {k:24s} mean {s[v].mean():.5f}   median {np.median(s[v]):.5f}   ({int(v.sum())})") for k, v in G.items()]; w = np.argsort(-s)[:6]; print("   worst windows (index: mismatch):", ", ".join(f"{i}: {s[i]:.3f}" for i in w))
            h = os.path.join(HERE, "history.csv"); new = not os.path.exists(h); o = open(h, "a", newline=""); csv.writer(o).writerows(([["time", "data", "file", "sha256", "judged", "ms"]] if new else []) + [[time.strftime("%Y-%m-%d %H:%M:%S"), "windows_dev.npz", os.path.basename(path), hashlib.sha256(open(path, "rb").read()).hexdigest()[:12], f"{tot:.5f}", f"{ms:.1f}"]]); o.close(); sys.stdout.flush()
