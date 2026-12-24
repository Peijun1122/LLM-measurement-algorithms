"""Label-free judge for event-camera programs. Usage:  py judge_tool.py [--data FILE.npz] PROGRAM.py [PROGRAM2.py ...]
Each file must define estimate(x, y, t, p) -> (u, v), pixels per second at the centre of a 128x128 patch at t = 0. Prints the judged error (pixels per second, lower is better) and its parts; appends to history.csv.
 response : all events are moved by a known extra velocity; the answer must change by exactly that      split : two random halves of the scene must give the same answer
 leak     : only events outside the central 32x32 pixels are moved; the answer must not change (multiplied by how much surroundings and centre really differ)"""
import sys, os, time, hashlib, csv, numpy as np; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "lib")); import core
from concurrent.futures import ProcessPoolExecutor
def patches(Z, idx): o = Z["off"]; A = [Z[k] for k in ("x", "y", "t", "p", "own")]; return [tuple(a[o[i]:o[i + 1]].astype(bool if j == 4 else float) for j, a in enumerate(A)) for i in idx]
def _part(a): path, data, idx = a; Z = np.load(data); return idx, core._exam(("events", path, patches(Z, idx), Z["V"][idx], float(Z["vmax"]), [int(q) for q in Z["q"][idx]]))
if __name__ == "__main__":
    A = sys.argv[1:]; data = os.path.join(HERE, "windows_dev.npz")
    if A[0] == "--data": data, A = os.path.abspath(A[1]), A[2:]
    Z = np.load(data); V, dif, g = Z["V"], Z["dif"], Z["g"]; n = len(V); ad = core.adapter("events"); E5 = patches(Z, range(5)); sp = np.hypot(*V.T) / .05; G = {f"recording {s}": g == s for s in np.unique(g)}; G.update({"slow patches, under 40 px/s": sp < 40, "40 to 120 px/s": (sp >= 40) & (sp < 120), "over 120 px/s": sp >= 120, "uneven motion inside the patch": np.hypot(*dif.T) / .05 > 25}); G = {k: v for k, v in G.items() if v.sum() >= 5}
    with ProcessPoolExecutor(int(os.environ.get("JUDGE_WORKERS", "6"))) as ex:
        for path in A:
            path = os.path.abspath(path); f = ad.load(path); f(*ad.whole(E5[0])); t0 = time.time(); [f(*ad.whole(e)) for e in E5 for _ in (0, 1)]; ms = (time.time() - t0) * 100; X = np.full((n, 17), np.nan)
            for idx, r in ex.map(_part, [(path, data, np.arange(n)[k::12]) for k in range(12)]): X[idx] = r
            X = X[None]; S = core.scores(X, V, 5., dif)["judge 11"][0] / .05; M, L = X[0, :, 2:6].reshape(-1, 2, 2), X[0, :, 7:11].reshape(-1, 2, 2); rms = lambda a: float(np.sqrt(np.mean(np.minimum(np.nan_to_num(a, nan=25.), 25.)))) / .05; R = np.sum((M - np.eye(2)) ** 2, (-1, -2)) / 2 * np.sum(V ** 2, 1) + X[0, :, 6]; K = np.sum(np.einsum("wij,wj->wi", L, dif) ** 2, -1); H = X[0, :, 12]
            print(f"\n{os.path.basename(path)}: JUDGED ERROR {S.mean():.2f} px/s   ({ms:.1f} ms per call, failed calls {int(np.isnan(X[0, :, 0]).sum())}, {n} patches)\n   {'patches':36s} judged  response  split   leak")
            for k, v in G.items(): print(f"   {k:36s} {S[v].mean():5.1f}    {rms(R[v]):5.1f}   {rms(H[v]):5.1f}  {rms(K[v]):5.1f}   ({int(v.sum())})")
            h = os.path.join(HERE, "history.csv"); new = not os.path.exists(h); o = open(h, "a", newline=""); csv.writer(o).writerows(([["time", "data", "file", "sha256", "judged", "ms"]] if new else []) + [[time.strftime("%Y-%m-%d %H:%M:%S"), os.path.basename(data), os.path.basename(path), hashlib.sha256(open(path, "rb").read()).hexdigest()[:12], f"{S.mean():.2f}", f"{ms:.1f}"]]); o.close(); sys.stdout.flush()
