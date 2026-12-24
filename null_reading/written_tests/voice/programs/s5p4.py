import numpy as np

def estimate(x):
    fs = 16000.0
    v = np.asarray(x, dtype=float).ravel()
    v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    n_total = v.size
    if n_total < 128:
        return 100.0
    v = v - np.mean(v)

    center = 800 if n_total >= 800 else n_total // 2
    L = min(1024, n_total)
    start = int(np.clip(center - L // 2, 0, n_total - L))
    seg = v[start:start + L]
    seg = (seg - np.mean(seg)) * np.hanning(L)

    nfft = 8192
    S = np.fft.rfft(seg, nfft)
    mag = np.abs(S)
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)

    band = (freqs >= 80.0) & (freqs <= 3800.0)
    if np.count_nonzero(band) < 8:
        return 100.0
    floor = float(np.median(mag[band])) * 0.5 + 1e-12

    logmag = np.log(mag + floor)
    cep = np.fft.irfft(logmag, nfft)[:nfft // 2]

    q_lo = int(np.floor(fs / 400.0))          # 40
    q_hi = int(np.ceil(fs / 65.0)) + 2        # ~249
    q_hi = min(q_hi, cep.size // 4)
    if q_hi <= q_lo + 2:
        return 100.0

    ref = cep[20:q_hi]
    mu = float(np.median(ref))
    sd = float(np.std(ref)) + 1e-12
    cn = (cep - mu) / sd

    def cinterp(q):
        i = int(np.floor(q))
        if i < 1:
            return 0.0
        if i >= cn.size - 1:
            return 0.0
        w = q - i
        return float(cn[i] * (1.0 - w) + cn[i + 1] * w)

    qs = np.arange(q_lo, q_hi + 1, dtype=float)
    scores = np.zeros(qs.size, dtype=float)

    for j, q in enumerate(qs):
        s = cinterp(q)
        s += 0.40 * cinterp(2.0 * q)
        s += 0.15 * cinterp(3.0 * q)
        if q * 0.5 >= 25.0:
            s -= 0.60 * cinterp(0.5 * q)
        # mild bias toward shorter periods to counter octave-down preference
        s -= 0.06 * (q - q_lo) / max(1.0, (q_hi - q_lo))
        scores[j] = s

    jmax = int(np.argmax(scores))
    q_best = float(qs[jmax])

    # parabolic refinement directly on the cepstrum
    qi = int(round(q_best))
    if 1 <= qi < cn.size - 1:
        y0, y1, y2 = cn[qi - 1], cn[qi], cn[qi + 1]
        den = y0 - 2.0 * y1 + y2
        if abs(den) > 1e-12:
            delta = 0.5 * (y0 - y2) / den
            delta = float(np.clip(delta, -0.5, 0.5))
        else:
            delta = 0.0
        q_ref = qi + delta
    else:
        q_ref = q_best

    if q_ref <= 0.0 or not np.isfinite(q_ref):
        q_ref = q_best
    if q_ref <= 0.0 or not np.isfinite(q_ref):
        return 100.0

    f0 = fs / q_ref
    if not np.isfinite(f0):
        return 100.0
    return float(np.clip(f0, 65.0, 400.0))
