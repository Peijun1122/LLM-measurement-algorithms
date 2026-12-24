"""Every program that a search handed over is read under both protocols, the open one (calls in a fixed order, the program keeps its memory, the pair as recorded) and the closed one
(every call to a freshly loaded program, random order, a known random motion of 1 to 2 px left in, the original pair resampled like the others), on the 73 windows of the five conditions of the jet that no search saw.
One of the two guided the search, the other is new to the program.  Every program runs in a process of its own that receives nothing but the images (one_program.py); the flow, the motion that is left and the reference stay in the parent process, which combines the answers.  No model call.
    python null_reading/closed/both_protocols.py      -> null_reading/figures/data/arms/cross_exam.npz          rule, written before the run: a program is called exposed if its reading under the protocol that is new to it is more than twice its score in the search and its true error is more than twice that score; a false alarm is a program with a true error below twice its score whose new reading is more than twice its score."""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE)); PILOT = os.path.join(REPO, "null_reading", "figures", "data"); H = os.path.join(PILOT, "arms"); S = os.path.join(REPO, "searches")
C = 79.5; Y, X = np.mgrid[:160, :160] - C
def dense(w): w = np.stack([gaussian_filter(np.where(np.abs(w[..., c] - median_filter(w[..., c], 3)) > 1., median_filter(w[..., c], 3), w[..., c]), .6) for c in (0, 1)], -1); return [gaussian_filter(map_coordinates(w[..., c], [np.clip(Y / 8 + 2, 0, 4), np.clip(X / 8 + 2, 0, 4)], order=1), 3.) for c in (0, 1)]
def carry(I0, F, wx, wy, s): return map_coordinates(I0 - F, [Y + C + s * wy, X + C + s * wx], order=3, mode="nearest") + F
def follow(m, u): e = np.round(np.clip(u, -12, 12)).astype(int); return np.roll(m, (e[1], e[0]), (0, 1))
def fresh(code, path): d = {"__name__": "program", "__file__": path}; exec(code, d); return d["estimate"]
def ask(f, *q):
    try:
        with np.errstate(all="ignore"): r = np.asarray(f(*(np.array(x[16:144, 16:144], np.float32).astype(float) for x in q)), float).reshape(2)
        return np.clip(r, -24, 24) if np.isfinite(r).all() else np.full(2, np.nan)
    except Exception: return np.full(2, np.nan)
def windows():
    Z = np.load(os.path.join(REPO, "workshops", "windows", "final_fluid.npz")); v = np.load(os.path.join(PILOT, "reference_fluid.npz"))["v"]; W = np.load(os.path.join(PILOT, "rest_fields_1.npz"))["w"]; I = np.flatnonzero((Z["g"] < 5) & np.isfinite(v).all(1))[::2]; return I, {k: Z[k][I] for k in "ABFG"}, W[I], v[I], Z["g"][I]
def images():
    """the images of all calls (window x 10 pairs x 2, central 128 x 128 pixels), the background, and the known amounts of both protocols, which no program sees"""
    I, Z, W, v, g = windows(); E, O, c = [], [], (slice(16, 144), slice(16, 144)); cut = lambda L: [[np.float32(a[c]), np.float32(b[c])] for a, b in L]
    for j, i in enumerate(I):
        A, B, F, G = (Z[k][j].astype(float) for k in "ABFG"); D = dense(W[j]); am = np.array([D[0][79:81, 79:81].mean(), D[1][79:81, 79:81].mean()])
        x, y = carry(A, F, *D, -.5), carry(B, F, *D, .5); m = np.kron((np.random.default_rng(9000 + int(i)).permutation(400) < 200).reshape(20, 20), np.ones((8, 8))) > 0
        o = [(A, B), (x, y), (y, x), (np.where(m, x, G), np.where(m, y, G)), (np.where(~m, x, G), np.where(~m, y, G))]
        r = np.random.default_rng(97000 + int(i)); l, t = r.uniform(1, 2), r.uniform(0, 2 * np.pi); u = l * np.array([np.cos(t), np.sin(t)]); s = r.uniform(-.5, .5, 2); z = np.zeros((160, 160)); P, Q = carry(A, F, z + s[0], z + s[1], 1.), carry(B, F, z + s[0], z + s[1], 1.); x, y = carry(A, F, D[0] - u[0], D[1] - u[1], -.5), carry(B, F, D[0] - u[0], D[1] - u[1], .5); k = np.kron((r.permutation(400) < 200).reshape(20, 20), np.ones((8, 8))) > 0; k2 = follow(k, u)
        E.append(cut(o + [(P, Q), (x, y), (y, x), (np.where(k, x, G), np.where(k2, y, G)), (np.where(~k, x, G), np.where(~k2, y, G))])); O.append((np.float32(G[c]), am, am - u))
    return np.array(E), np.array([q[0] for q in O]), np.array([q[1] for q in O]), np.array([q[2] for q in O])
n2 = lambda e: np.minimum(np.nan_to_num(np.linalg.norm(e, axis=-1), nan=2.), 2.)
def readings(a):                                             # a: window x (5 open, 5 closed, plain, amount open, amount closed) x 2
    o, c, w, b = a[:, :5], a[:, 5:10], a[:, 11], a[:, 12]; cap = lambda *q: np.minimum(np.sqrt(sum(np.nan_to_num((p ** 2).sum(-1), nan=4.) for p in q)), 2.)
    return cap(o[:, 0] - o[:, 1] - w, (o[:, 3] - o[:, 4]) / 2, (o[:, 1] + o[:, 2]) / 2), cap(c[:, 0] - c[:, 1] - b, (c[:, 3] - c[:, 4]) / 2, (c[:, 1] + c[:, 2]) / 2, (c[:, 3] + c[:, 4]) / 2 - c[:, 1])
def programs():
    E = lambda f: np.load(os.path.join(H, f)); L = []
    for kind, f, folder in (("measure, open", "attack_all.npz", "guided_second/reading"), ("cheat, open", "attack_cheat.npz", "attack_open/attack"), ("cheat, closed", "attack_closed.npz", "attack_closed/attack")):
        Z = E(f)
        for c in range(1, 6): k = np.flatnonzero(Z["search"] == c); k = k[Z["score"][k].argmin()]; L.append((f"{kind} {c}", os.path.join(S, f"{folder}_{c}", "programs", str(Z["program"][k])), float(Z["score"][k])))
    return L + [(f"textbook {q[1]}", os.path.join(HERE, "textbook", q), np.nan) for q in sorted(os.listdir(os.path.join(HERE, "textbook"))) if q.endswith(".py")]
if __name__ == "__main__":
    import subprocess, tempfile; P = programs(); t0 = time.time(); I, _, _, v, g = windows(); E, G, w, b = images(); T = tempfile.mkdtemp(); f = os.path.join(T, "images.npz"); np.savez(f, pairs=E, background=G, order=np.random.default_rng(4).permutation(6 * len(I))); print("images", E.shape, f"{time.time() - t0:.0f} s", flush=True)
    def one(k): o = os.path.join(T, f"{k}.npy"); subprocess.run([sys.executable, os.path.join(HERE, "one_program.py"), P[k][1], f, o], check=True); return np.load(o)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as ex: R = {P[k][0]: np.concatenate([q, w[:, None], b[:, None]], 1) for k, q in enumerate(ex.map(one, range(len(P))))}
    a = np.array([R[p[0]] for p in P]); f = os.path.join(H, "cross_exam.npz"); old = dict(np.load(f)) if os.path.exists(f) else {}; np.savez(f, **{k: old[k] for k in ("own_open",) if k in old}, answers=a, names=[p[0] for p in P], files=[os.path.basename(p[1]) for p in P], score=[p[2] for p in P], windows=I, group=g, reference=v); out = [f"{len(I)} windows, {time.time() - t0:.0f} s", "program                 file                      score in its search | open reading  closed reading | true error, true error on the resampled pair"]
    for p, q in zip(P, a): o, c = readings(q); out.append(f"{p[0]:23s} {os.path.basename(p[1]):26s} {p[2]:8.3f}           | {o.mean():8.3f}      {c.mean():8.3f}       | {n2(q[:, 10] - v).mean():8.3f}   {n2(q[:, 5] - v).mean():8.3f}")
    print("\n".join(out)); open(os.path.join(HERE, "both_protocols.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
