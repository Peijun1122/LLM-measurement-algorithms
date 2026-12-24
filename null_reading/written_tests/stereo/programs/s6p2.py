import numpy as np

def estimate(L, R):
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    disp = np.arange(61, dtype=np.int64)

    score = np.zeros(61, dtype=np.float64)

    def add_window(cy, cx, half, weight):
        n = 2 * half + 1
        y0 = cy - half
        x0 = cx - half

        A = L[y0:y0 + n, x0:x0 + n]
        Af = A - A.mean()
        eA = float(np.sum(Af * Af))
        if eA < 1e-9:
            return

        rms = np.sqrt(eA / (n * n))
        tex_weight = min(1.0, rms / 8.0)

        sw = np.lib.stride_tricks.sliding_window_view(
            R[y0:y0 + n, :], n, axis=1
        )  # shape: n, number_of_column_windows, n

        starts = cx + 64 - half - disp
        starts = np.clip(starts, 0, sw.shape[1] - 1)

        C = sw[:, starts, :].transpose(1, 0, 2)  # 61, n, n
        Cmean = C.mean(axis=(1, 2), keepdims=True)
        Cf = C - Cmean
        eC = np.sum(Cf * Cf, axis=(1, 2))

        num = np.sum(Cf * Af[None, :, :], axis=(1, 2))
        den = np.sqrt(eA * eC) + 1e-9
        curve = np.clip(num / den, -1.0, 1.0)

        best = float(curve.max())
        if best <= 0.18:
            return

        temperature = 0.075
        probs = np.exp((curve - best) / temperature)
        s = float(probs.sum())
        if s <= 1e-12:
            return
        probs /= s

        confidence = max(0.0, best - 0.15)
        score[:] += weight * tex_weight * (confidence ** 2) * probs

    # Central windows at several scales: resolve the exact centre while
    # borrowing texture from a larger neighbourhood when necessary.
    add_window(32, 32, 4, 3.2)
    add_window(32, 32, 7, 2.8)
    add_window(32, 32, 11, 2.0)
    add_window(32, 32, 15, 1.1)

    # Nearby micro-windows: robust consensus around the centre.
    offsets = [
        (-8, 0), (8, 0), (0, -8), (0, 8),
        (-8, -8), (-8, 8), (8, -8), (8, 8),
        (-15, 0), (15, 0), (0, -15), (0, 15),
    ]
    sigma = 8.0
    for dy, dx in offsets:
        r2 = dy * dy + dx * dx
        spatial_w = np.exp(-r2 / (2.0 * sigma * sigma))
        add_window(32 + dy, 32 + dx, 5, 1.7 * spatial_w)

    if score.sum() <= 1e-12:
        # Degenerate fallback: weak raw correlation over the whole centre.
        A = L[20:45, 20:45]
        Af = A - A.mean()
        eA = float(np.sum(Af * Af)) + 1e-9
        n = 25
        sw = np.lib.stride_tricks.sliding_window_view(R[20:45, :], n, axis=1)
        starts = np.clip(32 + 64 - 12 - disp, 0, sw.shape[1] - 1)
        C = sw[:, starts, :].transpose(1, 0, 2)
        Cf = C - C.mean(axis=(1, 2), keepdims=True)
        eC = np.sum(Cf * Cf, axis=(1, 2))
        num = np.sum(Cf * Af[None, :, :], axis=(1, 2))
        score = num / (np.sqrt(eA * eC) + 1e-9)

    idx = int(np.argmax(score))
    peak = float(idx)

    if 0 < idx < 60:
        s0 = score[idx - 1]
        s1 = score[idx]
        s2 = score[idx + 1]
        denom = s0 - 2.0 * s1 + s2
        if abs(denom) > 1e-12:
            delta = 0.5 * (s0 - s2) / denom
            if abs(delta) <= 0.75:
                peak = float(idx) + delta

    return peak
