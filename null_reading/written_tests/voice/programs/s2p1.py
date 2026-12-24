import numpy as np

def estimate(x):
    fs = 16000.0
    seg = np.asarray(x, dtype=float)[400:1200]
    seg = seg - np.mean(seg)
    seg = seg * np.hanning(seg.size)

    ac = np.correlate(seg, seg, mode='full')[seg.size - 1:]
    if ac[0] <= 0:
        return 100.0
    ac = ac / ac[0]

    lo = int(round(fs / 400.0))   # 40 samples
    hi = int(round(fs / 65.0))    # 246 samples
    hi = min(hi, ac.size - 1)

    lags = np.arange(lo, hi + 1)
    vals = ac[lo:hi + 1]

    peaks = []
    for i in range(1, vals.size - 1):
        if vals[i] >= vals[i - 1] and vals[i] >= vals[i + 1] and vals[i] > 0:
            peaks.append((lags[i], vals[i]))

    if peaks:
        best = max(v for _, v in peaks)
        for lag, v in peaks:
            if v >= 0.85 * best:
                return fs / float(lag)
        lag = max(peaks, key=lambda p: p[1])[0]
        return fs / float(lag)

    lag = lags[int(np.argmax(vals))]
    return fs / float(lag)
