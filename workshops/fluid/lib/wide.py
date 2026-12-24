"""Judge 11 for image pairs with as much context as professional software uses: E = (A, B, F, G), 160x160 pixels, the program reads the central 128x128 of A, B and G. F is the camera's own pattern (held still), G the median
background of the recording, which every program is given, as every user of such software has it. Same questions as images.py; removed particles are replaced by the background, not by a constant."""
import sys, importlib.util, numpy as np
N, W = 160, 128; O = (N - W) // 2; M0 = slice(N // 2 - 12, N // 2 + 12); c = lambda A: A[O:O + W, O:O + W].astype(float); K = np.fft.fftfreq(N)
def load(p): s = importlib.util.spec_from_file_location("w" + str(abs(hash(p))), p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m.estimate
def call(f, p):
    try:
        with np.errstate(all="ignore"): r = np.asarray(f(p[0].copy(), p[1].copy(), p[2].copy()), float).reshape(2)
        return np.clip(r, -24, 24) if np.isfinite(r).all() else np.array([np.nan, np.nan])
    except Exception: return np.array([np.nan, np.nan])
def whole(E): return c(E[0]), c(E[1]), c(E[3])
def shift(A, d): return np.fft.ifft2(np.fft.fft2(A) * np.exp(-2j * np.pi * (K[None] * d[0] + K[:, None] * d[1]))).real
def _roll(m, v): e = np.round(np.clip(v, -12, 12)).astype(int); return np.roll(m, (e[1], e[0]), (0, 1))
def _mid(v): m = np.zeros((N, N), bool); m[M0, M0] = True; return m, _roll(m, v)
def push(E, d, v, out, q): A, B, F, G = E; P = shift(B - F, d) + F; return c(A), c(np.where(_mid(v)[1], B, P) if out else P), c(G)
def halves(E, v, q): A, B, F, G = E; k = np.kron((np.random.default_rng(q + 5).permutation(400) < 200).reshape(20, 20), np.ones((8, 8))) > 0; kb = _roll(k, v); return [(c(np.where(u, A, G)), c(np.where(w, B, G)), c(G)) for u, w in ((k, kb), (~k, ~kb))]
def part(E, v, inner): A, B, F, G = E; m, mb = _mid(v); return (c(np.where(m, A, G)), c(np.where(mb, B, G)), c(G)) if inner else (c(np.where(m, G, A)), c(np.where(mb, G, B)), c(G))
