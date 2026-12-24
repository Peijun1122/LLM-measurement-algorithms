# Band areas: integrate marker bands above local straight baselines in the sample and references alike, then solve the small calibration system
import numpy as np
from scipy.optimize import nnls
from scipy.signal import medfilt

# (left, right) feet of the bands in cm^-1; the last ones measure water
BANDS = [(385, 440), (440, 485), (490, 535), (535, 580), (600, 655), (690, 725),
         (725, 760), (805, 830), (825, 855), (855, 885), (890, 950), (980, 1050),
         (1050, 1095), (1095, 1165), (1235, 1290), (1300, 1420), (1440, 1480),
         (2840, 3010), (1540, 1750)]


def estimate(y, w, P, W):
    S = np.vstack([P, W, y]).astype(float)
    m = medfilt(S[5], 7)
    d = S[5] - m
    s = 1.4826 * np.median(np.abs(d)) + 1e-9
    S[5] = np.where(np.abs(d) > 8 * s, m, S[5])
    dark = np.median(S[4][w < 270])
    rows, sig = [], []
    for a, b in BANDS:
        n = 3 if b - a < 120 else 8
        i, j = np.searchsorted(w, [a, b])
        L = S[:, i - n:i + n + 1].mean(1)
        R = S[:, j - n:j + n + 1].mean(1)
        t = (w[i:j + 1] - w[i]) / (w[j] - w[i])
        base = L[:, None] * (1 - t) + R[:, None] * t
        rows.append((S[:, i:j + 1] - base).sum(1))
        N = j - i + 1
        v = 70 + 0.3 * max(S[5, i:j + 1].mean() - dark, 0)
        sig.append(np.sqrt(v * (N + N * N / (2.0 * (2 * n + 1))) +
                           (0.01 * np.abs(rows[-1][:5]).max()) ** 2))
    M = np.array(rows) / np.array(sig)[:, None]
    # brightness is known to be 1 within a few per cent
    A = np.vstack([M[:, :5], np.ones(5) / 0.03])
    c = nnls(A, np.append(M[:, 5], 1 / 0.03))[0]
    return np.clip(c[:4] / max(c.sum(), 1e-9), 0, 1)
