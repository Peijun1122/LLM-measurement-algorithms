"""Stereo field: windows from the 27 training pairs of the ETH3D low-resolution two-view benchmark.  The reference (disparity from a laser scanner) is read here only to find pixels where one exists; the values go into a sealed file and are not printed.
    python stereo.py DATA_DIR OUT_DIR SEALED_DIR"""
import glob, hashlib, json, os, re, sys, numpy as np, cv2
DATA, OUT, SEAL = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True); os.makedirs(SEAL, exist_ok=True); SAMPLE = ("facade_1s", "terrace_1s", "electro_3s"); PER = {True: 12, False: 18}; W0, W1, H = 136, 72, 32
def pfm(p): f = open(p, "rb"); assert f.readline().strip() == b"Pf"; w, h = map(int, f.readline().split()); s = float(f.readline()); return np.frombuffer(f.read(), "<f4" if s < 0 else ">f4").reshape(h, w)[::-1].astype(float)
rng = np.random.default_rng(20261224); out = {True: [], False: []}; ref = {True: [], False: []}
for d in sorted(glob.glob(os.path.join(DATA, "two_view_training", "*"))):
    n = os.path.basename(d); a, b = (cv2.imread(os.path.join(d, f"im{k}.png"), 0) for k in (0, 1)); t = pfm(os.path.join(DATA, "two_view_training_gt", n, "disp0GT.pfm")); m = cv2.imread(os.path.join(DATA, "two_view_training_gt", n, "mask0nocc.png"), 0); ok = np.isfinite(t) & (m == 255) & (t >= 0) & (t <= 60); ok[:H] = ok[-H - 1:] = False; ok[:, :W0] = ok[:, -W1 - 1:] = False; s = n in SAMPLE; Y, X = np.nonzero(ok); order = rng.permutation(len(Y)); taken = []
    for k in order:
        if all((Y[k] - y) ** 2 + (X[k] - x) ** 2 >= 40 ** 2 for y, x in taken): taken.append((Y[k], X[k]))
        if len(taken) == PER[s]: break
    for y, x in taken: out[s].append((a[y - H:y + H + 1, x - W0:x + W1 + 1], b[y - H:y + H + 1, x - W0:x + W1 + 1], n)); ref[s].append(t[y, x])
    print(n, a.shape, "windows", len(taken), flush=True)
for s, name in ((True, "samples"), (False, "windows")): LW, RW = (np.array([q[k] for q in out[s]], np.uint8) for k in (0, 1)); np.savez_compressed(os.path.join(OUT, name + ".npz"), LW=LW, RW=RW, L=LW[:, :, 104:169], R=RW[:, :, 40:169], pair=np.array([q[2] for q in out[s]])); np.savez(os.path.join(SEAL, name + "_truth.npz"), v=np.array(ref[s])[:, None]); print(name, LW.shape)
print("range of the reference, for the description only: 1 % and 99 % quantile", np.round(np.quantile(np.concatenate([ref[True], ref[False]]), [.01, .99]), 0)); [print(hashlib.sha256(open(p, "rb").read()).hexdigest(), os.path.basename(p)) for p in sorted(glob.glob(os.path.join(SEAL, "*.npz")) + glob.glob(os.path.join(OUT, "*.npz")))]
