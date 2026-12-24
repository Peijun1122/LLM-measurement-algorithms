import numpy as np
from scipy.signal import butter, sosfiltfilt

def estimate(x):
    x = np.asarray(x, dtype=float)
    fs = 16000.0
    N = len(x)

    # Detrend and zero-phase band-pass: kill rumble/drift and hiss/mic colour.
    t = np.arange(N, dtype=float)
    A = np.vstack([t, np.ones(N)]).T
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    x = x - (A @ coef)
    sos = butter(4, [45.0 / (fs / 2.0), 1800.0 / (fs / 2.0)],
                 btype='band', output='sos')
    y = sosfiltfilt(sos, x)

    # Mild pre-emphasis to keep upper harmonics visible under the noise floor.
    y = np.append(y[0], y[1:] - 0.9 * y[:-1])

    # Hann frame centered on the requested moment (sample 800).
    L = 1024
    s = 800 - L // 2
    frame = y[s:s + L] * np.hanning(L)

    nfft = 4096
    mag = np.abs(np.fft.rfft(frame, nfft))
    logmag = np.log(mag + 1e-8)

    # Real cepstrum: quefrency index == lag in samples.
    cep = np.fft.irfft(logmag, nfft)

    qmin, qmax = 40, 246          # 400 Hz .. 65 Hz
    seg = cep[qmin:qmax + 1].astype(float)

    # Remove any slow cepstral trend (residual envelope / echo colour).
    n = len(seg)
    k = np.ones(15) / 15.0
    base = np.convolve(np.pad(seg, 7, mode='edge'), k, mode='valid')[:n]
    seg = seg - base

    def val_at(q):
        if qmin <= q <= qmax:
            return seg[q - qmin]
        return -np.inf

    def refine(q):
        y0, y1, y2 = val_at(q - 1), val_at(q), val_at(q + 1)
        if not np.isfinite(y0) or not np.isfinite(y2):
            return float(q)
        d = y0 - 2.0 * y1 + y2
        if abs(d) > 1e-12:
            delta = 0.5 * (y0 - y2) / d
            if -0.5 < delta < 0.5:
                return q + delta
        return float(q)

    # Strongest cepstral peak in the valid quefrency range.
    idx = int(np.argmax(seg))
    q_best = qmin + idx
    p_best = seg[idx]

    # Octave guard: a near-equal peak at half quefrency means double pitch.
    for _ in range(2):
        half = int(round(q_best / 2.0))
        if half < qmin:
            break
        lo = max(qmin, half - 3)
        hi = min(qmax, half + 3)
        j = lo + int(np.argmax(seg[lo - qmin:hi - qmin + 1]))
        if seg[j - qmin] > 0.0 and seg[j - qmin] >= 0.80 * p_best:
            q_best, p_best = j, seg[j - qmin]
        else:
            break

    q_est = refine(q_best)
    f0 = fs / q_est
    return float(np.clip(f0, 65.0, 400.0))
