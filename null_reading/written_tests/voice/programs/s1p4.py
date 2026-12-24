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
    N = 4096

    L = min(n, 800)
    if L < 64:
        return 100.0
    s = (n - L) // 2
    frame = x[s:s + L].astype(np.float64).copy()
    frame -= frame.mean()
    if L > 2:
        frame = np.concatenate(([frame[0]], frame[1:] - 0.85 * frame[:-1]))

    win = np.hanning(L)
    spec = np.abs(np.fft.rfft(frame * win, N))
    eps = 1e-10 * (float(np.max(spec)) + 1e-20)
    logm = np.log(spec + eps)

    freqs = np.fft.rfftfreq(N, 1.0 / fs)
    core = (freqs >= 90.0) & (freqs <= 3500.0)
    if np.sum(core) > 20:
        lf = np.log(freqs[core])
        A = np.vstack([lf, np.ones_like(lf)]).T
        coef, *_ = np.linalg.lstsq(A, logm[core], rcond=None)
        logm = logm - (coef[0] * np.log(np.maximum(freqs, 1e-3)) + coef[1])

    w = np.zeros_like(freqs)
    w[(freqs >= 110.0) & (freqs <= 3300.0)] = 1.0
    lo_r = (freqs >= 60.0) & (freqs < 110.0)
    hi_r = (freqs > 3300.0) & (freqs <= 3900.0)
    if np.any(lo_r):
        w[lo_r] = 0.5 * (1.0 - np.cos(np.pi * (freqs[lo_r] - 60.0) / 50.0))
    if np.any(hi_r):
        w[hi_r] = 0.5 * (1.0 + np.cos(np.pi * (freqs[hi_r] - 3300.0) / 600.0))
    logm = logm * w

    cep = np.fft.irfft(logm, N)

    lo = max(lag_min, 2)
    hi = min(lag_max, N // 2 - 2)
    if hi <= lo:
        return 100.0

    seg = cep[lo:hi + 1]
    peaks = []
    for idx in range(1, seg.size - 1):
        v = seg[idx]
        if v > seg[idx - 1] and v >= seg[idx + 1] and v > 0:
            peaks.append(lo + idx)

    if peaks:
        vals = np.array([cep[t] for t in peaks])
        best_val = float(vals.max())
        chosen = None
        for t, v in zip(peaks, vals):
            if v >= 0.8 * best_val:
                chosen = t
                break
        tau0 = chosen if chosen is not None else peaks[int(np.argmax(vals))]
    else:
        tau0 = lo + int(np.argmax(seg))

    tau = float(tau0)
    if 1 < tau0 < N // 2 - 1:
        a, b, c = cep[tau0 - 1], cep[tau0], cep[tau0 + 1]
        den = a - 2.0 * b + c
        if abs(den) > 1e-15:
            shift = 0.5 * (a - c) / den
            if -1.0 < shift < 1.0:
                tau = tau0 + shift

    if tau <= 0 or not np.isfinite(tau):
        return 100.0
    f = fs / tau
    return float(np.clip(f, fmin, fmax))
