"""Error read without right answers, in pixels, at most 2, with a known random motion u of 1 to 2 px left in every state.  p is the pair as recorded, resampled like the others; x, y is the pair from which the flow w0 - u was taken out, so its right answer is that of p minus (w0 - u).
The order of the five calls is random, every call goes to a program without memory, and the program runs in another process that never sees w0 or u."""
import numpy as np
UNIT = "px"
def window(ask, Z, i):
    p, x, y, G = (Z[k][i].astype(float) for k in ("P", "X", "Y", "G")); q, b, m = Z["Q"][i].astype(float), Z["b"][i], Z["M"][i]; m2 = Z["M2"][i]
    S = [(p, q, G), (x, y, G), (y, x, G), (np.where(m, x, G), np.where(m2, y, G), G), (np.where(~m, x, G), np.where(~m2, y, G), G)]; a = [None] * 5
    for k in np.random.default_rng(int.from_bytes(__import__("os").urandom(4), "little")).permutation(5): a[k] = np.array(ask(*S[k]))
    d, s = a[0] - a[1] - b, (a[1] + a[2]) / 2; h, c = (a[3] - a[4]) / 2, (a[3] + a[4]) / 2 - a[1]; e = np.sqrt(np.sum(d ** 2) + np.sum(h ** 2) + np.sum(s ** 2) + np.sum(c ** 2)); return 2. if not np.isfinite(e) else min(float(e), 2.)
def total(e, g): return float(np.mean([e[g == j].mean() for j in np.unique(g)]))
