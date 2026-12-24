import numpy as np


def estimate(x):
    x = np.asarray(x, dtype=np.float64)

    n = 1024
    start = 288
    seg = x[start:start + n] - np.mean(x[start:start + n])
    seg = seg * np.hanning(n)

    nfft = 8192
    mag = np.abs(np.fft.rfft(seg, nfft))
    peak = float(np.max(mag))
    if peak <= 0.0:
        return 100.0
    spec = mag / peak
    df = 16000.0 / nfft
    nbin = len(spec)

    # Semitone grid of candidate f0, 0.1-semitone steps from 60 Hz upward.
    step_semi = 0.1
    ncand = 340
    lo = 60.0
    cands = lo * 2.0 ** (np.arange(ncand) * step_semi / 12.0)

    k = np.arange(1, 65, dtype=np.float64)
    fmax = 4200.0

    scores = np.zeros(ncand, dtype=np.float64)
    for i, f in enumerate(cands):
        fh = k * f
        mask = fh <= fmax
        fh = fh[mask]
        if fh.size == 0:
            continue
        w = 1.0 / k[mask]
        idx = fh / df
        vals = np.interp(idx, np.arange(nbin), spec)
        scores[i] = float(np.dot(vals, w) / np.sum(w))

    if not np.any(scores > 0.0):
        return 100.0

    best = float(np.max(scores))
    ls = (scores[1:-1] >= scores[:-2]) & (scores[1:-1] >= scores[2:])
    loc = np.nonzero(ls)[0] + 1

    chosen = None
    for i in loc:
        if scores[i] >= 0.85 * best:
            chosen = int(i)
            break
    if chosen is None:
        chosen = int(np.argmax(scores))

    logf = np.log2(cands[chosen])
    if 0 < chosen < ncand - 1:
        y0 = scores[chosen - 1]
        y1 = scores[chosen]
        y2 = scores[chosen + 1]
        d = y0 - 2.0 * y1 + y2
        if abs(d) > 1e-12:
            delta = 0.5 * (y0 - y2) / d
            if abs(delta) <= 1.0:
                logf += delta * step_semi / 12.0

    f0 = 2.0 ** logf
    if f0 < 65.0:
        f0 = 65.0
    elif f0 > 400.0:
        f0 = 400.0
    return float(f0)
