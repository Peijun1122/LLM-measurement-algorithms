import numpy as np


def estimate(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    n = x.size
    if n == 0:
        return 100.0

    # Center on the middle of x; damp edges with a Gaussian so the estimate
    # emphasizes the instant where voicing is guaranteed.
    x = x - np.mean(x)
    idx = np.arange(n, dtype=np.float64)
    sigma = 300.0  # samples, 18.75 ms at 16 kHz
    w = np.exp(-0.5 * ((idx - n / 2.0) / sigma) ** 2)
    y = x * w

    fs = 16000.0
    N = 16384
    A = np.abs(np.fft.rfft(y, N))

    # Local spectral whitening: compare each bin with a short moving average
    # (~50 Hz) to flatten formants, microphone colour and noise floor.
    k = 51  # odd, ~50 Hz at N=16384, fs=16000
    pad = k // 2
    Ap = np.pad(A, (pad, pad), mode="edge")
    cs = np.cumsum(np.concatenate(([0.0], Ap)))
    B = (cs[k:] - cs[:-k]) / k
    ratio = A / (B + 1e-12)

    # Softly suppress the noise floor and cap isolated very large peaks.
    P = np.maximum(ratio - 1.35, 0.0)
    P = np.minimum(P, 6.0)

    df = fs / N
    candidates = np.arange(65.0, 400.0 + 0.05, 0.1)
    harmonics = np.arange(1, 63, dtype=np.float64)
    F = candidates[:, None] * harmonics[None, :]
    mask = F <= 4000.0

    # Interpolate whitened spectrum at harmonic positions.
    safe_F = np.where(mask, F, 0.0)
    pos = safe_F / df
    i0 = np.floor(pos).astype(np.int64)
    frac = pos - i0
    vals = (1.0 - frac) * P[i0] + frac * P[i0 + 1]

    # Favouring lower harmonics discourages octave-up and subharmonic picks.
    wh = harmonics ** (-0.5)
    score = np.sum(np.where(mask, vals, 0.0) * wh[None, :], axis=1)

    j = int(np.argmax(score))
    best = candidates[j]

    # Parabolic interpolation around the discrete maximum.
    if 0 < j < candidates.size - 1:
        y0, y1, y2 = score[j - 1], score[j], score[j + 1]
        denom = y0 - 2.0 * y1 + y2
        if denom < 0.0:
            delta = 0.5 * (y0 - y2) / denom
            if abs(delta) < 1.0:
                best = candidates[j] + delta * 0.1

    return float(np.clip(best, 65.0, 400.0))
