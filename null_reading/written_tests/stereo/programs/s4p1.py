import numpy as np

def estimate(L, R):
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    H, W = L.shape
    cy, cx = H // 2, W // 2
    yy, xx = np.mgrid[0:H, 0:W]
    rr = (yy - cy) ** 2 + (xx - cx) ** 2
    dmax = 60
    dvals = np.arange(dmax + 1, dtype=np.float64)

    def ncc_curve(sigma):
        wt = np.exp(-rr / (2.0 * sigma * sigma))
        sw = wt.sum()
        lm = np.sum(wt * L) / sw
        lc = L - lm
        wlc = wt * lc
        lvar = np.sum(wlc * lc)
        out = np.zeros(dmax + 1, dtype=np.float64)
        for d in range(dmax + 1):
            start = 64 - d
            J = R[:, start:start + W]
            jm = np.sum(wt * J) / sw
            jc = J - jm
            jvar = np.sum(wt * jc * jc)
            den = np.sqrt(max(lvar, 0.0) * max(jvar, 0.0))
            if den > 1e-9:
                out[d] = np.sum(wlc * jc) / den
            else:
                out[d] = 0.0
        std_l = np.sqrt(max(lvar / sw, 0.0))
        return out, std_l

    curves = []
    reli = []
    for sigma in (18.0, 12.0, 7.0):
        c, std_l = ncc_curve(sigma)
        curves.append(c)
        peak = np.max(c) - np.median(c)
        r = min(max(std_l / 10.0, 0.0), 1.0)
        r *= 0.2 + 0.8 * min(max(peak / 0.25, 0.0), 1.0)
        reli.append(max(r, 1e-4))

    reli = np.asarray(reli, dtype=np.float64)
    score = np.zeros(dmax + 1, dtype=np.float64)
    for c, r in zip(curves, reli):
        score += r * c
    score /= np.sum(reli)

    best = int(np.argmax(score))
    d = float(best)

    if 0 < best < dmax:
        s0 = score[best - 1]
        s1 = score[best]
        s2 = score[best + 1]
        denom = s0 + s2 - 2.0 * s1
        if denom < -1e-9:
            delta = (s0 - s2) / (2.0 * denom)
            delta = float(np.clip(delta, -0.5, 0.5))
            d += delta

    return float(np.clip(d, 0.0, 60.0))
