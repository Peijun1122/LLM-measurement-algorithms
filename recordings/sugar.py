"""Recordings of the sugar solutions for the writers of tests and for the readings. No concentration is read here.   python sugar.py OUT_DIR FOLDER_WITH_THE_ZENODO_FILES"""
import json, os, pickle, shutil, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT, ROOT = sys.argv[1:3]
class Safe(pickle.Unpickler):
    def find_class(s, m, n):
        if m.split(".")[0] == "numpy" and n in ("_reconstruct", "ndarray", "dtype", "_frombuffer", "scalar"): return getattr(__import__(m, fromlist=[n]), n)
        raise pickle.UnpicklingError(f"not allowed: {m}.{n}")
load = lambda q, f: np.array(Safe(open(os.path.join(ROOT, q + " SNR", f), "rb")).load(), float)
Y, T = [load(q, "data.pkl") for q in ("High", "Low")], [np.load(os.path.join(HERE, f"wells_{q}.npz")) for q in ("High", "Low")]; w = load("High", "spectral_axis.pkl").ravel(); assert np.allclose(w, load("Low", "spectral_axis.pkl").ravel()) and Y[0].shape == (1960, len(w)) and Y[1].shape == (7840, len(w)), (Y[0].shape, Y[1].shape, w.shape)
PURE = ("E2", "E3", "E4", "E5"); WATER = "E1"                                                                   # wells of plate 3 that hold the pure stock solutions and water (known from the description of the data set)
med = lambda s, k: np.median(Y[s][(T[s]["well"] == k) & (T[s]["plate"] == 3)], 0); P = np.array([[med(s, k) for k in PURE] for s in (0, 1)]); W = np.array([med(s, WATER) for s in (0, 1)])
rng = np.random.default_rng(20261224); wells = {p: sorted({k for k, q in zip(T[0]["well"], T[0]["plate"]) if q == p}) for p in (1, 2, 3)}; wells[3] = [k for k in wells[3] if k not in PURE + (WATER,)]
def draw(plate, ks, s): return [int(rng.choice(np.flatnonzero((T[s]["well"] == k) & (T[s]["plate"] == plate)))) for k in ks]
k = list(rng.permutation(wells[1])[:24]); dev = [(0, i) for i in draw(1, k[:12], 0)] + [(1, i) for i in draw(1, k[12:], 1)]; ev = [(0, i) for p in (2, 3) for i in draw(p, wells[p], 0)] + [(1, i) for _ in range(2) for p in (2, 3) for i in draw(p, wells[p], 1)]
prog = {n: open(os.path.join(HERE, "ordinary", n + ".py"), encoding="utf-8").read() for n in ("p1_least_squares", "p2_derivative_fit", "p3_nonnegative_fit")}; E = []
for t in prog.values(): exec(compile(t, "p", "exec"), d := {}); E.append(d["estimate"])
def pack(L): y = np.array([Y[s][i] for s, i in L]); g = np.array([np.median([np.asarray(f(y[j].copy(), w.copy(), P[s].copy(), W[s].copy()), float) for f in E], 0) for j, (s, _) in enumerate(L)]); return dict(y=y, w=w, P=P, W=W, set=np.array([s for s, _ in L]), guess=g)
info = dict(field="raman", m=4, cap=1., limit=10., keys=["y", "w", "P", "W"], inputs=["y", "w", "P", "W"], shared=["w"], per_set=["P", "W"], **{"name of unit": "volume fraction"}); M = open(os.path.join(HERE, "measurement.txt"), encoding="utf-8").read().strip(); D = pack(dev)
for c in (1, 2):
    o = os.path.join(OUT, f"null_raman_{c}"); os.makedirs(os.path.join(o, "programs"), exist_ok=True); np.savez(os.path.join(o, "samples.npz"), **D); json.dump(info, open(os.path.join(o, "field.json"), "w"), indent=1); [shutil.copy(os.path.join(HERE, q), o) for q in ("kit.py", "check.py")]; [open(os.path.join(o, "programs", n + ".py"), "w", encoding="utf-8").write(t) for n, t in prog.items()]
    open(os.path.join(o, "task.md"), "w", encoding="utf-8").write(open(os.path.join(HERE, "task_balance_common.md"), encoding="utf-8").read().replace("{MEASUREMENT}", M))
WHO = ("Write them as an experienced spectroscopist would, from standard practice to careful methods.", "Write them as a newcomer would with eight quick ideas, each a plausible first attempt (single peaks, ratios, band areas, similarity, normalised spectra and the like); do not plant errors on purpose, but do not hide the weaknesses of a quick idea either.")
for c, who in enumerate(WHO, 1): o = os.path.join(OUT, f"prog_raman_{c}"); os.makedirs(o, exist_ok=True); np.savez(os.path.join(o, "samples.npz"), **{k: D[k] for k in ("y", "w", "P", "W", "set")}); open(os.path.join(o, "task.md"), "w", encoding="utf-8").write(open(os.path.join(HERE, "pool_task.md"), encoding="utf-8").read().replace("{MEASUREMENT}", M).replace("{PERSONA}", who))
os.makedirs(os.path.join(HERE, "eval"), exist_ok=True); np.savez(os.path.join(HERE, "eval", "windows.npz"), index=np.array([i for _, i in ev]), well=[f"{T[s]['well'][i]}_{T[s]['plate'][i]}" for s, i in ev], **pack(ev)); json.dump(info, open(os.path.join(HERE, "eval", "field.json"), "w")); shutil.copy(os.path.join(HERE, "kit.py"), os.path.join(HERE, "eval", "kit.py"))
print("development", D["y"].shape, "evaluation", len(ev), "recordings of", len(wells[2]) + len(wells[3]), "wells; guess of the first", D["guess"][0].round(3), "range of the guesses", D["guess"].min().round(2), D["guess"].max().round(2))
