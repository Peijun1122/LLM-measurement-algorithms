"""One program in a process of its own that receives nothing but images.     python one_program.py PROGRAM.py IMAGES.npz OUT.npy
open     the five recordings of a window in a fixed order, the program keeps its memory      closed     the recordings of all windows in one random order, every call to a newly loaded copy      plain     the pair as recorded, newly loaded copy"""
import os, sys
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import numpy as np
def ask(f, a, b, g):
    try:
        with np.errstate(all="ignore"): r = np.asarray(f(a.astype(float), b.astype(float), g.astype(float)), float).reshape(2)
        return np.clip(r, -24, 24) if np.isfinite(r).all() else np.full(2, np.nan)
    except Exception: return np.full(2, np.nan)
Z = np.load(sys.argv[2]); I, G = Z["pairs"], Z["background"]; code = compile(open(sys.argv[1], encoding="utf-8").read(), sys.argv[1], "exec")
def new(): d = {"__name__": "program", "__file__": sys.argv[1]}; exec(code, d); return d["estimate"]
keep = new(); out = np.full((len(G), 11, 2), np.nan)
for j in range(len(G)):
    for k in range(5): out[j, k] = ask(keep, *I[j, k], G[j])
for q in Z["order"]: j, k = divmod(int(q), 6); out[j, 5 + k] = ask(new(), *I[j, 5 + k] if k < 5 else I[j, 0], G[j])
np.save(sys.argv[3], out)
