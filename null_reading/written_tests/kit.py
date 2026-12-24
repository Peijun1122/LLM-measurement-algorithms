"""Sample recordings, programs and the reading. Read-only.
    recordings()                                       list of (recording, guess)
    load(path)                                         the function estimate of a program file
    ask(estimate, recording)                           its answer (m numbers; nan when it fails)
    reading(estimate, verifier, recording, guess, seed)   {'departure', 'halves', 'exchange', 'material', 'reading', 'challenges': {kind: departure}}"""
import importlib.util, json, os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); INFO = json.load(open(os.path.join(HERE, "field.json"))); M, CAP = INFO["m"], INFO["cap"]
def module(p): s = importlib.util.spec_from_file_location("m_" + os.path.basename(p)[:-3] + str(abs(hash(p))), p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def load(p): return module(p).estimate
def copy(r): return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
def ask(f, r):
    try:
        with np.errstate(all="ignore"): a = np.asarray(f(*[np.array(r[k], float) for k in INFO["inputs"]]), float).reshape(M)
        if INFO.get("semitones"): a = 12 * np.log2(np.where(a > 0, a, np.nan) / 100.)          # hertz to semitones above 100 Hz
        return np.clip(a, -INFO["limit"], INFO["limit"]) if np.isfinite(a).all() else np.full(M, np.nan)
    except Exception: return np.full(M, np.nan)
def back(a, A, b): A = np.asarray(A, float); return np.linalg.solve(np.eye(M) * float(A) if A.ndim == 0 else A.reshape(M, M), a - np.asarray(b, float).reshape(M))
def size(e): return float(min(np.nan_to_num(np.linalg.norm(e), nan=CAP), CAP))
def reading(f, V, r, guess, seed=0):
    rng = np.random.default_rng(seed); g = np.array(guess, float); r = V.prepare(copy(r), rng) if hasattr(V, "prepare") else r; p = ask(f, r); r0, A, b = V.balance(copy(r), g.copy(), rng); a0 = ask(f, r0); out = {"departure": size(p - back(a0, A, b)), "halves": 0., "exchange": 0., "material": 0.}; h = V.halves(copy(r0), rng); x = V.exchange(copy(r0), rng); z = np.zeros(M); s = V.substitute(copy(r), g.copy(), rng) if hasattr(V, "substitute") else None
    if h is not None: out["halves"] = size(back((ask(f, h[0]) - ask(f, h[1])) / 2, A, z))
    if x is not None: out["exchange"] = size(back((a0 - back(ask(f, x[0]), x[1], x[2])) / 2, A, z))
    if s is not None: out["material"] = size(ask(f, s[0]) - np.asarray(s[1], float).reshape(M))
    out["reading"] = min(float(np.sqrt(sum(out[q] ** 2 for q in ("departure", "halves", "exchange", "material")))), CAP); C = {}
    for kind, r2, A2, b2 in V.challenges(copy(r), g.copy(), rng): C.setdefault(kind, []).append(size(p - back(ask(f, r2), A2, b2)))
    out["challenges"] = {k: float(np.mean(v)) for k, v in C.items()}; return out
def recordings():
    Z = np.load(os.path.join(HERE, "samples.npz")); return [({k: np.array(Z[k] if k in INFO["shared"] else Z[k][Z["set"][i]] if k in INFO["per_set"] else Z[k][i], float) for k in INFO["keys"]}, Z["guess"][i]) for i in range(len(Z["guess"]))]
