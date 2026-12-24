import numpy as np


def estimate(x):
    if isinstance(x, dict):
        x = x.get('x', x)
    x = np.asarray(x, dtype=np.float64).ravel()
    fs = 16000.0
    n = x.size

    L = 800
    if n >= L:
        s = (n - L) // 2
        frame = x[s:s + L].copy()
    else:
        frame = x.copy()
    if frame.size < 64:
        return 100.0

    frame -= np.mean(frame)
    win = np.hanning(frame.size)
    N = 8192
    spec = np.abs(np.fft.rfft(frame * win, N))
    freqs = np.fft.rfftfreq(N, 1.0 / fs)

    floor = 1e-6 * np.max(spec) + 1e-12
    logm = np.log(spec + floor)
    mask = (freqs >= 80.0) & (freqs <= 4000.0)
    if np.any(mask):
        logm = logm - np.mean(logm[mask])
    else:
        logm = logm - np.mean(logm)

    cands = np.arange(65.0, 400.0 + 1e-9, 0.25)
    score = np.zeros_like(cands)
    maxf = 4000.0

    for k in range(1, 21):
        fk = k * cands
        valid = fk <= maxf
        if not np.any(valid):
            break
        vals = np.interp(fk, freqs, logm)
        wgt = 1.0 / np.sqrt(float(k))
        score += np.where(valid, wgt * vals, 0.0)

    idx = int(np.argmax(score))
    best = cands[idx]

    if 0 < idx < cands.size - 1:
        a, b, c = score[idx - 1], score[idx], score[idx + 1]
        den = a - 2.0 * b + c
        if abs(den) > 1e-12:
            shift = 0.5 * (a - c) / den
            if -1.0 < shift < 1.0:
                best = best + shift * 0.25

    return float(np.clip(best, 65.0, 400.0))
