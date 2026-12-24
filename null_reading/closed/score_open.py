"""Error read without right answers, in pixels, at most 2. a and b are the images A and B of the same window after a known flow was taken out of them (A carried forward, B backward by half of it; w0 is that flow at
the centre), so that almost nothing moves any more. The right answer for (a, b) is the right answer for (A, B) minus w0, exactly. At rest the two images can be exchanged and the right answer only changes its sign."""
import numpy as np
UNIT = "px"; M = [np.kron((np.random.default_rng(9000 + i).permutation(400) < 200).reshape(20, 20), np.ones((8, 8))) > 0 for i in range(60)]
def window(ask, Z, i):
    A, B, G, a, b = (Z[k][i].astype(float) for k in "ABGab"); w0 = Z["w0"][i]; p, g, x = ask(A, B, G), ask(a, b, G) + w0, w0 - ask(b, a, G); h = [ask(np.where(m, a, G), np.where(m, b, G), G) for m in (M[i], ~M[i])]
    e = np.sqrt(np.sum((p - g) ** 2) + np.sum((h[0] - h[1]) ** 2) / 4 + np.sum((g - x) ** 2) / 4); return 2. if np.isnan(e) else min(e, 2.)
def total(e, g): return float(np.mean([e[g == j].mean() for j in np.unique(g)]))
