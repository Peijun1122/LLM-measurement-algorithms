"""E-RAFT (Gehrig et al., 3DV 2021; trained on DSEC with lidar labels, or on MVSEC) on the event windows of the test recordings. Reads no reference.

   python run_eraft.py CODE_FOLDER CHECKPOINT_FOLDER      CODE_FOLDER = https://github.com/uzh-rpg/E-RAFT , CHECKPOINT_FOLDER holds dsec.tar, mvsec_20.tar, mvsec_45.tar

 The network sees 256x256 pixels (the whole 240x180 sensor for the slider) and 100 to 200 ms of events; our programs see 64x64 pixels and 50 ms. Both window lengths are tried for every model; the best combination
 will be picked afterwards WITH the reference, which favours the network. Conventions are checked against the answers of our own program (which are not a reference): the two must agree roughly on the first camera."""
import sys, os, glob, time, types, numpy as np, torch; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(sys.argv[1])); dev = "cuda" if torch.cuda.is_available() else "cpu"
from model.eraft import ERAFT
def norm(v): m = v != 0; n = m.sum((1, 2, 3)).clamp(min=1); mu = (v * m).sum((1, 2, 3)) / n; sd = torch.sqrt((((v - mu[:, None, None, None]) * m) ** 2).sum((1, 2, 3)) / n).clamp(min=1e-6); return torch.where(m, (v - mu[:, None, None, None]) / sd[:, None, None, None], v)
@torch.no_grad()
def run(net, V, C, h):                                       # V: (n, old/new, 15, H, W), C: (column, row), h: window length in seconds -> velocity in pixels per second, mean over the central 16x16 pixels
    out = []
    for i in range(0, len(V), 8): x = torch.tensor(V[i:i + 8].astype(np.float32) / 32, device=dev); _, f = net(image1=norm(x[:, 0]), image2=norm(x[:, 1]), iters=12); f = f[-1].cpu().numpy(); out += [g[:, int(y) - 8:int(y) + 8, int(c) - 8:int(c) + 8].mean((1, 2)) / h for g, (c, y) in zip(f, C[i:i + 8])]
    return np.array(out)
if __name__ == "__main__":
    ours = np.load(os.path.join(HERE, "our_answers_T1.npz")); out = {}; print("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
    for ck in ("dsec", "mvsec_20", "mvsec_45"):
        p = os.path.join(sys.argv[2], ck + ".tar")
        if not os.path.exists(p): print("missing", p); continue
        net = ERAFT(config={"subtype": "standard"}, n_first_channels=15); net.load_state_dict(torch.load(p, map_location="cpu", weights_only=False)["model"]); net = net.to(dev).eval()
        for f in sorted(glob.glob(os.path.join(HERE, "events_*.npz"))):
            net.image_padder.pad_height = net.image_padder.pad_width = None; Z = np.load(f); s = os.path.basename(f)[7:-4]; V, C = Z["V"], Z["centre"]
            for k, h in enumerate((.1, .05)): t = time.time(); v = run(net, V[:, k], C, h); out[f"{ck}|{int(h*1000)}ms|{s}"] = v; o = ours[s]; print(f"{ck:9s} {int(h*1000):4d} ms  {s:18s} median distance to our program {np.median(np.linalg.norm(v - o, axis=1)):6.1f} px/s, median speed ours {np.median(np.hypot(*o.T)):6.1f}, network {np.median(np.hypot(*v.T)):6.1f}   ({time.time()-t:.0f} s)", flush=True)
    np.savez_compressed(os.path.join(HERE, "eraft_answers.npz"), **out); print("saved eraft_answers.npz", len(out))
