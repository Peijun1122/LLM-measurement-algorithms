import numpy as np

def estimate(x):
    fs = 16000.0
    seg = np.asarray(x, dtype=float)[400:1200]
    seg = seg - np.mean(seg)
    seg = seg * np.hanning(seg.size)

    N = 2048
    buf = np.zeros(N)
    buf[:seg.size] = seg

    spec = np.abs(np.fft.rfft(buf))
    spec = np.maximum(spec, 1e-9)
    logspec = np.log(spec)

    cep = np.fft.irfft(logspec, n=N)

    lo = int(round(fs / 400.0))
    hi = int(round(fs / 65.0))
    hi = min(hi, N // 2 - 1)

    lags = np.arange(lo, hi + 1)
    vals = cep[lo:hi + 1]

    peaks = []
    for i in range(1, vals.size - 1):
        if vals[i] >= vals[i - 1] and vals[i] >= vals[i + 1]:
            peaks.append((lags[i], vals[i]))

    if peaks:
        lag = max(peaks, key=lambda p: p[1])[0]
        return fs / float(lag)

    lag = lags[int(np.argmax(vals))]
    return fs / float(lag)
