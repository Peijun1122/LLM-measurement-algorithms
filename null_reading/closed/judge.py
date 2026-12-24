"""python judge.py FILE.py      prints the score of a program (lower is better) and writes history.csv"""
import csv, hashlib, importlib.util, json, os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import score
def load(p): s = importlib.util.spec_from_file_location("m_" + os.path.basename(p)[:-3], p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m.estimate
def ask(f, *q):
    try:
        with np.errstate(all="ignore"): r = np.asarray(f(*(np.array(x[16:144, 16:144], float) for x in q)), float).reshape(2)
        return np.clip(r, -24, 24) if np.isfinite(r).all() else np.full(2, np.nan)
    except Exception: return np.full(2, np.nan)
if __name__ == "__main__":
    path = os.path.abspath(sys.argv[1]); H = os.path.join(HERE, "history.csv"); used = len(open(H).readlines()) - 1 if os.path.exists(H) else 0; LIMIT = json.load(open(os.path.join(HERE, "limit.json")))
    if used >= LIMIT: sys.exit(f"all {LIMIT} judge runs are used")
    Z = np.load(os.path.join(HERE, "windows.npz")); Z = {k: Z[k] for k in Z.files}; f = load(path); ask(f, *(Z[k][0] for k in "ABG")); t = time.time(); [ask(f, *(Z[k][i] for k in "ABG")) for i in range(0, 30, 6)]; ms = (time.time() - t) * 200
    e = np.array([score.window(lambda *q: ask(f, *q), Z, i) for i in range(len(Z["g"]))]); s = score.total(e, Z["g"]); print(f"{os.path.basename(path)}: SCORE {s:.4f} {score.UNIT}   ({ms:.0f} ms per call; judge run {used + 1} of {LIMIT})\n   per recording: " + "  ".join(f"{n} {score.total(e[Z['g'] == j], Z['g'][Z['g'] == j]):.4f}" for j, n in enumerate(Z["names"])))
    new = not os.path.exists(H); o = open(H, "a", newline=""); csv.writer(o).writerows(([["time", "file", "sha256", "score", "ms"]] if new else []) + [[time.strftime("%Y-%m-%d %H:%M:%S"), os.path.basename(path), hashlib.sha256(open(path, "rb").read()).hexdigest()[:12], f"{s:.5f}", f"{ms:.0f}"]]); o.close()
