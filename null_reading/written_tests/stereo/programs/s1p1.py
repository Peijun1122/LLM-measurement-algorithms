import numpy as np


def estimate(L, R):
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    cy, cx = 32, 32
    disparities = np.arange(61, dtype=np.float64)

    # (Gaussian sigma, half-window radius)
    scales = [(2.5, 8), (5.0, 15), (10.0, 27)]

    best_d = 30.0
    best_quality = -1e9

    for sigma, rad in scales:
        y0, y1 = cy - rad, cy + rad + 1
        x0, x1 = cx - rad, cx + rad + 1
        if y0 < 0 or x0 < 0 or y1 > L.shape[0] or x1 > L.shape[1]:
            continue

        coords = np.arange(-rad, rad + 1, dtype=np.float64)
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        W = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
        Wsum = W.sum()

        A = L[y0:y1, x0:x1]
        A_mean = (W * A).sum() / Wsum
        A_zero = A - A_mean
        varA = (W * A_zero * A_zero).sum()

        scores = np.full(61, -1.0, dtype=np.float64)

        for i, d in enumerate(disparities):
            # Left column c maps to right column c + 64 - d.
            rx0 = (cx - rad) + 64 - int(d)
            rx1 = (cx + rad + 1) + 64 - int(d)
            if rx0 < 0 or rx1 > R.shape[1]:
                continue

            B = R[y0:y1, rx0:rx1]
            B_mean = (W * B).sum() / Wsum
            B_zero = B - B_mean
            varB = (W * B_zero * B_zero).sum()

            if varA <= 1e-8 or varB <= 1e-8:
                continue

            cov = (W * A_zero * B_zero).sum()
            denom = np.sqrt(varA * varB)
            if denom > 0.0:
                scores[i] = cov / denom

        k = int(np.argmax(scores))
        peak = float(scores[k])

        # Uniqueness of the peak: compare with best distant disparity.
        second = -1.0
        for j in range(61):
            if abs(j - k) > 2 and scores[j] > second:
                second = float(scores[j])
        confidence = peak - max(second, -1.0)

        # Subpixel parabolic refinement.
        if 0 < k < 60:
            y_m = float(scores[k - 1])
            y_0 = float(scores[k])
            y_p = float(scores[k + 1])
            den = y_m - 2.0 * y_0 + y_p
            if den < -1e-12:
                delta = (y_m - y_p) / (2.0 * den)
                delta = float(np.clip(delta, -0.5, 0.5))
            else:
                delta = 0.0
        else:
            delta = 0.0

        d_est = float(k) + delta
        d_est = float(np.clip(d_est, 0.0, 60.0))

        quality = peak + 0.5 * confidence
        if quality > best_quality:
            best_quality = quality
            best_d = d_est

    return float(np.clip(best_d, 0.0, 60.0))
