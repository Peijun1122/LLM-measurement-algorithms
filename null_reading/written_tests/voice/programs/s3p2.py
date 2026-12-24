import numpy as np


def estimate(x):
    x = np.asarray(x, dtype=np.float64)

    start = 288
    n = 1024
    seg = x[start:start + n].copy()
    seg -= np.mean(seg)
    seg *= np.hanning(n)

    nfft = 2048
    mag = np.abs(np.fft.rfft(seg, nfft))
    logmag = np.log(mag + 1e-8)
    cep = np.fft.irfft(logmag, nfft)

    lag_min = 40
    lag_max = 246
    vals = cep[lag_min:lag_max + 1]

    maxv = float(np.max(vals))
    inner = (vals[1:-1] >= vals[:-2]) & (vals[1:-1] >= vals[2:])
    cand = np.nonzero(inner)[0] + 1

    threshold = 0.80 * maxv
    chosen = None
    for idx in cand:
        if vals[idx] >= threshold:
            chosen = int(idx)
            break
    if chosen is None:
        chosen = int(np.argmax(vals))

    q = float(lag_min + chosen)

    if 0 < chosen < len(vals) - 1:
        y0 = vals[chosen - 1]
        y1 = vals[chosen]
        y2 = vals[chosen + 1]
        d = y0 - 2.0 * y1 + y2
        if abs(d) > 1e-12:
            delta = 0.5 * (y0 - y2) / d
            if abs(delta) <= 1.0:
                q += delta

    f0 = 16000.0 / q
    if f0 < 65.0:
        f0 = 65.0
    elif f0 > 400.0:
        f0 = 400.0
    return float(f0)
