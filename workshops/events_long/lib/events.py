"""Adapter for wide event patches: E = (x, y, t, p, own), 128x128 pixels plus rim, t in [-0.1, 0.1] seconds, own marks the sensor's own events. Every event moves by velocity x time. An event marks the moment an edge reaches
a pixel: place and time are both exact, so the moved event stays exactly on the moved edge and is not rounded. Programs report pixels per second; here everything is in pixels per window."""
import importlib.util, numpy as np
T, H, INNER = 0.05, 64, 16; MODE = "free"                    # velocities are counted in pixels per 50 ms, as for the smaller patches
def load(p): s = importlib.util.spec_from_file_location("e" + str(abs(hash(p))), p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m.estimate
def crop(x, y, t, p): k = (np.abs(x) < H) & (np.abs(y) < H); x, y, t, p = x[k], y[k], t[k], p[k]; o = np.argsort(t, kind="stable"); return x[o], y[o], t[o], p[o]
def call(f, p):
    try:
        with np.errstate(all="ignore"): r = np.asarray(f(*(q.copy() for q in p)), float).reshape(2)
        return np.clip(r, -2000, 2000) * T if np.isfinite(r).all() else np.array([np.nan, np.nan])
    except Exception: return np.array([np.nan, np.nan])
def whole(E): return crop(*E[:4])
def _inner(E, v): x, y, t = E[:3]; return (np.abs(x - v[0] / T * t) < INNER) & (np.abs(y - v[1] / T * t) < INNER)
def push(E, d, v, out, q):
    x, y, t, p, own = E; m = ~own & ~_inner(E, v) if out else ~own; r = np.random.default_rng(q + 991); jx, jy = r.uniform(-.5, .5, (2, len(x))) if MODE == "dither" else np.zeros((2, len(x))); X, Y = x + jx + d[0] / T * t, y + jy + d[1] / T * t
    if MODE != "free": X, Y = np.round(X), np.round(Y)
    return crop(np.where(m, X, x), np.where(m, Y, y), t, p)
def halves(E, v, q): x, y, t, p, own = E; X, Y = x - v[0] / T * t, y - v[1] / T * t; b = (np.floor((Y + 60) / 4).astype(int) * 64 + np.floor((X + 60) / 4).astype(int)) % 4096; k = (np.random.default_rng(q + 5).permutation(4096) < 2048)[b]; return [crop(x[s], y[s], t[s], p[s]) for s in (k, ~k)]
def part(E, v, inner): k = _inner(E, v) == inner; return crop(*(a[k] for a in E[:4]))
