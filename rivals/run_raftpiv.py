"""RAFT-PIV (Lagemann et al., Nature Machine Intelligence 2021) with the authors' own code and their four trained models, on the windows of our fluid tests. Reads no reference.

   python run_raftpiv.py CODE_FOLDER            CODE_FOLDER = the unpacked Code Ocean capsule (flowNetsRAFT.py, precomputed_ckpts/ ...)

 The network may see 256x256 pixels, far more than the 48x48 windows of the programs. Four ways of preparing the images are tried, because the real images are darker than the synthetic training images; the best one
 will be picked afterwards WITH the reference, which favours the network. First a self-check on synthetic particles with a known shift: if its error is not small, the conventions are wrong and the run stops."""
import sys, os, time, json, types, numpy as np, torch; HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(sys.argv[1]); sys.path.insert(0, CODE); dev = "cuda" if torch.cuda.is_available() else "cpu"
from flowNetsRAFT import RAFT; from flowNetsRAFT256 import RAFT256
def model(name):
    big = "256" in name; a = types.SimpleNamespace(amp=False, upsample="convex", iters=16 if big else 12, batch_size=1, batch_size_test=1); m = RAFT256(a) if big else RAFT(); c = torch.load(os.path.join(CODE, "precomputed_ckpts", name, "ckpt.tar"), map_location="cpu", weights_only=True)["model_state_dict"]; c = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in c.items()}; r = m.load_state_dict(c, strict=big); print(name, "loaded", r if not big else ""); return m.to(dev).eval(), a, big
tri = np.minimum(np.arange(1, 33), np.arange(32, 0, -1)) / 16.5; SPL = torch.tensor(np.outer(tri, tri), dtype=torch.float32)      # weight of a 32x32 patch when overlapping patches are merged
@torch.no_grad()
def flow256(m, a, I): x = torch.tensor(I, dtype=torch.float32, device=dev) / 256; return torch.cat([m(q, torch.zeros_like(q), args=a)[0][-1] for q in x.split(8)]).cpu().numpy()
@torch.no_grad()
def centre32(m, a, I, C):                                    # I: pairs (n, 2, H, W), C: (pair, column, row) of window centres; patches every 8 pixels that contain the central 10x10 pixels are merged as in the authors' script
    P, who, off = [], [], [(dx, dy) for dy in (-8, 0, 8) for dx in (-8, 0, 8)]
    for w, (k, cx, cy) in enumerate(C):
        for dx, dy in off: P.append(I[k, :, cy - 16 + dy:cy + 16 + dy, cx - 16 + dx:cx + 16 + dx]); who.append((w, dx, dy))
    x = torch.tensor(np.stack(P), dtype=torch.float32, device=dev) / 256; f = torch.cat([m(q, torch.zeros_like(q), args=a)[0][-1] for q in x.split(64)]).cpu(); num, den = np.zeros((len(C), 2)), np.zeros(len(C))
    for (w, dx, dy), g in zip(who, f): s = np.s_[:, 11 - dy:21 - dy, 11 - dx:21 - dx]; k = SPL[s[1:]]; num[w] += (g[s] * k).sum((1, 2)).numpy(); den[w] += float(k.sum())
    return num / den[:, None]
def prepare(F, how):                                         # F: (pairs, 2, 256, 256) raw counts of one recording
    F = F.astype(np.float32)
    if how == "raw": return np.clip(F, 0, 255)
    b = np.percentile(F, 1) if how != "background" else np.median(F, (0, 1), keepdims=True); G = np.clip(F - b, 0, None); G = np.clip(G / max(np.percentile(G, 99.8), 1e-6), 0, 1); return 255 * (np.sqrt(G) if how == "root" else G)
def particles(shift, n=2, seed=0):                           # synthetic check images
    r = np.random.default_rng(seed); y, x = np.mgrid[0:256, 0:256]; out = []
    for _ in range(n):
        p, b = r.uniform(-12, 268, (3600, 2)), r.uniform(.4, 1, 3600); A = []
        for d in ((0, 0), shift):
            I = np.zeros((256, 256))
            for (px, py), q in zip(p + d, b):
                i, j = int(round(px)), int(round(py)); s = np.s_[max(0, j - 4):max(0, j + 5), max(0, i - 4):max(0, i + 5)]; I[s] += q * np.exp(-((x[s] - px) ** 2 + (y[s] - py) ** 2) / (2 * 1.0 ** 2))
            A.append(np.clip(I * 255, 0, 255))
        out.append(A)
    return np.array(out, np.float32)
if __name__ == "__main__":
    Z = {k: z[k] for f in ("fluid_frames.npz", "frames_T7.npz") for z in [np.load(os.path.join(HERE, f))] for k in z.files}; conds = sorted({k.split("_")[1] for k in Z}); out = {}; print("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
    for name in sorted(os.listdir(os.path.join(CODE, "precomputed_ckpts"))):
        m, a, big = model(name); d = (3.3, -1.7); I = particles(d); C = np.array([[k, x, y] for k in (0, 1) for x in (90, 128, 170) for y in (90, 128, 170)]); v = np.array([flow256(m, a, I)[k, :, y - 5:y + 5, x - 5:x + 5].mean((1, 2)) for k, x, y in C]) if big else centre32(m, a, I, C); e = np.linalg.norm(v - d, axis=1).mean(); print(f"   self-check, shift {d}: mean answer {v.mean(0).round(3)}, error {e:.3f} px", flush=True); assert e < .3, "conventions are wrong, stop"
        for how in ("raw", "stretch", "root", "background"):
            t = time.time()
            for s in ("T7", "T3", "T1", "T2"):
                for c in conds:
                    I = prepare(Z[f"{s}_{c}_frames"], how); w = Z[f"{s}_{c}_windows"]; C = np.c_[w[:, 0], w[:, 1] + 24, w[:, 2] + 24]
                    if big: f = flow256(m, a, I); v = np.array([f[k, :, y - 5:y + 5, x - 5:x + 5].mean((1, 2)) for k, x, y in C])
                    else: v = centre32(m, a, I, C)
                    out[f"{name}|{how}|{s}|{c}"] = v
            print(f"   {how}: {time.time() - t:.0f} s", flush=True)
    np.savez_compressed(os.path.join(HERE, "raftpiv_answers.npz"), **out); print("saved raftpiv_answers.npz", len(out))
