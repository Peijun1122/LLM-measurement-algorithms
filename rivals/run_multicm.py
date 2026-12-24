"""The public multi-scale contrast maximisation for event cameras (Shiba et al., ECCV 2022, TPAMI 2024) with the authors' code, unchanged, on wide windows around the event patches of the test recordings. Reads no reference.

   git clone https://github.com/tub-rip/event_based_optical_flow
   pip install "optuna==2.10.1" "scikit-image" plotly opencv-python-headless pyyaml hdf5plugin h5py pillow matplotlib
   python run_multicm.py event_based_optical_flow [--workers 8]

 It sees 256x256 pixels (the whole 240x180 sensor for the slider), our programs see 64x64. Four settings are run; the best is picked afterwards WITH the reference, which favours this method.
 The package writes its own log lines to the screen and to multicm.log; nothing is switched off."""
import argparse, logging, os, sys, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor

ap = argparse.ArgumentParser(); ap.add_argument("code"); ap.add_argument("--workers", type=int, default=8); A = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.abspath(A.code))
logging.basicConfig(level=logging.INFO, filename=os.path.join(HERE, "multicm.log"), format="%(asctime)s %(process)d %(name)s %(levelname)s %(message)s")
SETTINGS = {"50 ms, smooth 0.01": (.025, .01), "100 ms, smooth 0.01": (.05, .01), "50 ms, smooth 0.001": (.025, .001), "50 ms, smooth 0.1": (.025, .1)}


def solve(E, H, W, half, tv, scale=5, vmax=400.):
    """E: x, y, t (microseconds from the window centre), polarity. Returns the dense flow (2, H, W) of the package, row direction first."""
    import torch
    from src import solver
    torch.set_num_threads(1); np.random.seed(0); torch.manual_seed(0)
    e = E[np.abs(E[:, 2]) <= half * 1e6]; ev = np.stack([e[:, 1], e[:, 0], (e[:, 2] - e[:, 2].min()) * 1e-6, e[:, 3]], 1).astype(np.float64); q = 2 ** (scale - 1)
    s = solver.collections["pyramidal_patch_contrast_maximization"]((H, W), calibration_parameter={}, solver_config={"method": "pyramidal_patch_contrast_maximization", "time_aware": False, "patch": {"initialize": "random", "scale": scale, "crop_height": H // q * q, "crop_width": W // q * q, "filter_type": "bilinear"}, "motion_model": "2d-translation", "warp_direction": "first", "parameters": ["trans_x", "trans_y"], "cost": "hybrid", "outer_padding": 0, "cost_with_weight": {"multi_focal_normalized_gradient_magnitude": 1., "total_variation": tv}, "iwe": {"method": "bilinear_vote", "blur_sigma": 1}}, optimizer_config={"n_iter": 40, "method": "Newton-CG", "max_iter": 25, "parameters": {"trans_x": {"min": -vmax, "max": vmax}, "trans_y": {"min": -vmax, "max": vmax}}}, output_config={"output_dir": ".", "show_interactive_result": False}, visualize_module=None)
    return np.asarray(s.motion_to_dense_flow(s.optimize(ev))).reshape(2, H, W)


def go(a):
    name, c, H, W, setting = a; tmp = os.path.join(HERE, "tmp_multicm", str(os.getpid())); os.makedirs(tmp, exist_ok=True); os.chdir(tmp); E = np.load(os.path.join(HERE, "wide_events.npz"))[name]; t = time.time()
    try:
        d = solve(E, H, W, *SETTINGS[setting]); x, y = int(round(c[0])), int(round(c[1])); v = d[:, y - 8:y + 8, x - 8:x + 8].mean((1, 2)); return name, setting, (float(v[1]), float(v[0])), time.time() - t, ""
    except Exception as e:
        logging.exception("window %s failed", name); return name, setting, (np.nan, np.nan), time.time() - t, repr(e)[:200]


if __name__ == "__main__":
    Z = np.load(os.path.join(HERE, "wide_events.npz")); N = [str(q) for q in Z["names"]]; C = dict(zip(N, Z["centre"])); size = lambda n: (256, 256) if n.startswith("dsec") else (180, 240); out = {}
    for s in SETTINGS:
        t = time.time()
        with ProcessPoolExecutor(A.workers) as ex:
            R = []
            for r in ex.map(go, [(n, C[n], *size(n), s) for n in N]):
                R.append(r)
                if len(R) % 10 == 0: print(f"PROGRESS {s}: {len(R)} of {len(N)} windows, {time.time() - t:.0f} s", flush=True)
        out[s] = np.array([r[2] for r in R]); bad = [r for r in R if r[4]]; print(f"{s}: {len(R)} windows, {time.time() - t:.0f} s, failed {len(bad)}", bad[0][4] if bad else "", flush=True)
        np.savez_compressed(os.path.join(HERE, "multicm_answers.npz"), names=np.array(N), **{k: v for k, v in out.items()})
    print("saved multicm_answers.npz")
