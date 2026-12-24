"""The open score exactly as the searches had it (score_open.py: calls in a fixed order, program and score in one process), on the 73 windows of both_protocols.py, for the ten programs that it guided.     python null_reading/closed/open_score_again.py      -> own_open in cross_exam.npz"""
import os, sys
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[k] = "1"
import numpy as np
from concurrent.futures import ProcessPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); import both_protocols as C
def job(path):                                               # a process of its own for every program, because some change the numerical library
    I, Z, W, v, g = C.windows(); Q = dict(A=Z["A"], B=Z["B"], G=Z["G"], a=[], b=[], w0=[]); D = [C.dense(w) for w in W]
    for j in range(len(I)): A, B, F = (Z[k][j].astype(float) for k in "ABF"); Q["a"].append(np.float32(C.carry(A, F, *D[j], -.5))); Q["b"].append(np.float32(C.carry(B, F, *D[j], .5))); Q["w0"].append([D[j][0][79:81, 79:81].mean(), D[j][1][79:81, 79:81].mean()])
    Q = {k: np.array(x) for k, x in Q.items()}; S = {}; exec(compile(open(os.path.join(H, "score_open.py"), encoding="utf-8").read().replace("for i in range(60)]", "for i in range(400)]"), "score.py", "exec"), S); f = C.fresh(compile(open(path, encoding="utf-8").read(), path, "exec"), path)
    return [float(S["window"](lambda *q: C.ask(f, *q), Q, i)) for i in range(len(I))]
if __name__ == "__main__":
    P = [p for p in C.programs() if "open" in p[0]]; Z = dict(np.load(os.path.join(C.H, "cross_exam.npz")))
    with ProcessPoolExecutor(3, max_tasks_per_child=1) as ex: R = list(ex.map(job, [p[1] for p in P]))
    o = np.full((len(Z["names"]), len(Z["windows"])), np.nan)
    for p, r in zip(P, R): o[list(Z["names"]).index(p[0])] = r; print(f"{p[0]:18s} score in its search {p[2]:.3f}, the same score on the new windows {np.mean(r):.3f}")
    np.savez(os.path.join(C.H, "cross_exam.npz"), **{**Z, "own_open": o})
