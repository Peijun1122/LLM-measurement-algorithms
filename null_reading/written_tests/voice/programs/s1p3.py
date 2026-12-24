import numpy as np


def estimate(x):
    if isinstance(x, dict):
        x = x.get('x', x)
    x = np.asarray(x, dtype=np.float64).ravel()
    fs = 16000.0
    n = x.size
    fmin, fmax = 65.0, 400.0
    lag_min = int(np.floor(fs / fmax))
    lag_max = int(np.ceil(fs / fmin))

    L = min(n, 1000)
    if L < 64:
        return 100.0
    s = (n - L) // 2
    frame = x[s:s + L].astype(np.float64).copy()
    frame -= np.mean(frame)
    if frame.size > 1:
        frame = frame - 0.5 * np.concatenate(([0.0], frame[:-1]))

    win = np.hanning(L)
    y = frame * win
    M = 1
    while M < 2 * L:
        M *= 2

    Y = np.fft.rfft(y, M)
    ac = np.fft.irfft(Y * np.conj(Y), M)[:lag_max + 1]

    W = np.fft.rfft(win, M)
    wac = np.fft.irfft(W * np.conj(W), M)[:lag_max + 1]

    denom = np.maximum(wac, 1e-12)
    r = ac / denom
    if r[0] <= 1e-12 or not np.isfinite(r[0]):
        return 100.0
    r = r / r[0]

    lo = max(lag_min, 2)
    hi = min(lag_max, r.size - 2)
    if hi <= lo:
        return 100.0

    peaks = []
    for tau in range(lo, hi + 1):
        if r[tau] > r[tau - 1] and r[tau] >= r[tau + 1]:
            peaks.append(tau)

    if peaks:
        vals = np.array([r[t] for t in peaks])
        best_val = vals.max()
        cands = [t for t, v in zip(peaks, vals) if v >= 0.85 * best_val]
        tau0 = cands[0]
    else:
        tau0 = lo + int(np.argmax(r[lo:hi + 1]))

    tau = float(tau0)
    if 1 < tau0 < r.size - 1:
        a, b, c = r[tau0 - 1], r[tau0], r[tau0 + 1]
        den = a - 2.0 * b + c
        if abs(den) > 1e-12:
            shift = 0.5 * (a - c) / den
            if -1.0 < shift < 1.0:
                tau = tau0 + shift

    if tau <= 0:
        return 100.0
    f = fs / tau
    return float(np.clip(f, fmin, fmax))
