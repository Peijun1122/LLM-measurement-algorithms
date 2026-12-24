import numpy as np
from scipy.ndimage import uniform_filter


def _rank_transform(img, r=2):
    H, W = img.shape
    pad = np.pad(img, r, mode="edge")
    rank = np.zeros((H, W), dtype=np.float64)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            neigh = pad[r + dy:r + dy + H, r + dx:r + dx + W]
            rank += (neigh < img)
    return rank


def estimate(L, R):
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)

    # Mild smoothing reduces camera noise before rank transform.
    Ls = uniform_filter(L, size=3, mode="nearest")
    Rs = uniform_filter(R, size=3, mode="nearest")

    RL = _rank_transform(Ls)
    RR = _rank_transform(Rs)

    cy, cx = 32, 32
    yy, xx = np.mgrid[0:65, 0:65]
    dist2 = (yy - cy) ** 2 + (xx - cx) ** 2

    disparities = np.arange(61)

    best_d = 30.0
    best_sharp = -1e9

    for sigma in (4.0, 10.0):
        W = np.exp(-dist2 / (2.0 * sigma * sigma))
        Wsum = W.sum()

        costs = np.empty(61, dtype=np.float64)
        for i, d in enumerate(disparities):
            shift = 64 - int(d)
            RRs = RR[:, shift:shift + 65]
            diff = np.abs(RL - RRs)
            costs[i] = (W * diff).sum() / Wsum

        k = int(np.argmin(costs))
        cmin = float(costs[k])

        # Best competing minimum at least 2 px away.
        second = np.inf
        for j in range(61):
            if abs(j - k) > 2 and costs[j] < second:
                second = float(costs[j])

        mean_cost = float(costs.mean())
        denom = max(mean_cost - cmin, 1e-9)
        sharpness = (second - cmin) / denom if np.isfinite(second) else 0.0

        # Parabolic subpixel refinement on the minimum.
        delta = 0.0
        if 0 < k < 60:
            ym = costs[k - 1]
            y0 = costs[k]
            yp = costs[k + 1]
            den = ym - 2.0 * y0 + yp
            if den > 1e-12:
                delta = (ym - yp) / (2.0 * den)
                delta = float(np.clip(delta, -0.5, 0.5))
        d_est = float(np.clip(float(k) + delta, 0.0, 60.0))

        if sharpness > best_sharp:
            best_sharp = sharpness
            best_d = d_est

    return float(np.clip(best_d, 0.0, 60.0))
