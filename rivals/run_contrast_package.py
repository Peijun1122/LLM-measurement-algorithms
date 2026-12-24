"""A public package for contrast maximisation with events (T. Stoffregen, events_contrast_maximization, GitHub; Stoffregen and Kleeman, CVPR 2019) on the windows of our event tests.
Its nine objective functions, its warp, its image of warped events and its optimiser (BFGS, numeric gradient) are used unchanged. Two ways to start:
  shipped   from zero velocity, as the package does
  grid      from the best point of a 50 px/s grid over +-500 x +-300 px/s, scored by the package's own objective (the same grid as our own best hand-made method; favours the package)
and four patch half-widths around the centre (12, 18, 24, 32 pixels; 32 is all that the discovered programs see). No reference is read here."""
import sys, os, types, time, warnings, numpy as np; warnings.filterwarnings("ignore")
import scipy.ndimage, scipy.optimize as opt
sys.modules.setdefault("scipy.ndimage.filters", scipy.ndimage)      # old import path used by the package
os.environ.setdefault("MPLBACKEND", "Agg")
PK = os.path.join(os.environ["CONTRAST_PACKAGE"], "utils")         # the cloned repository events_contrast_maximization
WIDTH = (12, 18, 24, 32); X0, Y0 = 120., 90.                         # the patch sits in the middle of the package's 180x240 image
NAMES = ("variance", "rms", "sos", "soe", "moa", "isoa", "sosa", "zhu", "r1")
CONF = [(s, n, w) for s in ("shipped", "grid") for n in NAMES for w in WIDTH]


def package():
    if PK not in sys.path: sys.path.append(PK)
    import torch; torch.set_num_threads(1); import objectives as O, warps as W
    make = dict(variance=O.variance_objective, rms=O.rms_objective, sos=O.sos_objective, soe=O.soe_objective, moa=O.moa_objective, isoa=O.isoa_objective, sosa=O.sosa_objective, zhu=O.zhu_timestamp_objective, r1=O.r1_objective)
    return O, W.linvel_warp(), make


def one(E):
    """velocities (px/s) of all settings for one window E = (x, y, t, p): centred pixels, seconds, sign"""
    O, warp, make = package(); size = (180, 240); out = np.full((len(CONF), 2), np.nan); x, y, t, p = (np.asarray(q, float) for q in E)
    for w in WIDTH:
        k = (np.abs(x) < w) & (np.abs(y) < w); o = np.argsort(t[k], kind="stable"); a, b, s, q = x[k][o] + X0, y[k][o] + Y0, t[k][o], np.sign(p[k][o]) + (p[k][o] == 0) * -1.
        if len(a) < 20: continue
        s = s - s[0]; grid = [(float(u), float(v)) for u in range(-500, 501, 50) for v in range(-300, 301, 50)]; L = {n: [] for n in NAMES}; ob = {n: make[n]() for n in NAMES}
        for g in grid:
            im = {pol: O.get_iwe(np.array(g), a, b, s, q, warp, size, use_polarity=pol)[0] for pol in (True, False)}
            for n in NAMES: L[n].append(ob[n].evaluate_function(np.array(g), a, b, s, q, warp, size) if n == "zhu" else ob[n].evaluate_function(iwe=im[ob[n].use_polarity].copy()))
        for n in NAMES:
            for start, x0 in (("shipped", np.zeros(2)), ("grid", np.array(grid[int(np.nanargmin(L[n]))]))):
                f = make[n]()
                try: v = opt.fmin_bfgs(f.evaluate_function, x0, args=(a, b, s, q, warp, size, None), epsilon=1, disp=False)
                except Exception: v = np.full(2, np.nan)
                out[CONF.index((start, n, w))] = v
    return out
