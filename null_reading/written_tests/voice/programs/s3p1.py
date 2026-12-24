import numpy as np


def estimate(x):
    x = np.asarray(x, dtype=np.float64)

    # Central 1024 samples around sample 800, within the 1600-sample buffer.
    start = 288
    n = 1024
    seg = x[start:start + n].copy()
    seg -= np.mean(seg)

    nfft = 2048
    spec = np.fft.rfft(seg, nfft)
    ac = np.fft.irfft(spec * np.conj(spec), nfft)[:n]

    sq = seg * seg
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])

    lag_min = 36
    lag_max = 252
    lags = np.arange(lag_min, lag_max + 1)
    e_left = csum[n - lags]
    e_right = csum[n] - csum[lags]
    denom = np.sqrt(np.maximum(e_left * e_right, 1e-20))
    vals = ac[lags] / denom

    # Local maxima inside the lag range.
    inner = (vals[1:-1] >= vals[:-2]) & (vals[1:-1] >= vals[2:])
    cand = np.nonzero(inner)[0] + 1

    maxv = float(np.max(vals))
    threshold = max(0.85 * maxv, 0.35)
    chosen = None
    for idx in cand:
        if vals[idx] >= threshold:
            chosen = int(idx)
            break
    if chosen is None:
        chosen = int(np.argmax(vals))

    lag = float(lags[chosen])

    # Parabolic refinement of the selected autocorrelation peak.
    if 0 < chosen < len(vals) - 1:
        y0 = vals[chosen - 1]
        y1 = vals[chosen]
        y2 = vals[chosen + 1]
        d = y0 - 2.0 * y1 + y2
        if abs(d) > 1e-12:
            delta = 0.5 * (y0 - y2) / d
            if abs(delta) <= 1.0:
                lag += delta

    f0 = 16000.0 / lag
    if f0 < 65.0:
        f0 = 65.0
    elif f0 > 400.0:
        f0 = 400.0
    return float(f0)
