import numpy as np


def estimate(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    N = x.size
    fs = 16000.0
    if N < 64:
        return 100.0

    x = x - np.mean(x)
    # Taper so the middle of the window dominates and circular effects stay low.
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(N) / (N - 1))
    y = x * win

    # Band-pass roughly 400-4000 Hz to remove rumble and hiss.
    Y = np.fft.rfft(y)
    freqs = np.fft.rfftfreq(N, 1.0 / fs)
    band = ((freqs >= 400.0) & (freqs <= 4000.0)).astype(np.float64)
    # Smooth edges of the band mask.
    k = 9
    ker = np.ones(k) / k
    band = np.convolve(band, ker, mode="same")
    Yb = Y * band

    # Analytic signal via one-sided spectrum -> Hilbert envelope.
    M = 4096
    Z = np.zeros(M // 2 + 1, dtype=np.complex128)
    Z[: Yb.size] = Yb
    Z[1:] *= 2.0
    env = np.abs(np.fft.irfft(Z, M)[:N])

    # Emphasise glottal pulses and remove slow drift.
    env = env - np.mean(env)
    env = np.maximum(env, 0.0) ** 2
    env = env - np.mean(env)

    # Autocorrelation via FFT (linear, zero padded).
    L = 1
    while L < 2 * N:
        L *= 2
    E = np.fft.rfft(env, L)
    r = np.fft.irfft(E * np.conj(E), L)
    r0 = r[0] + 1e-12
    r = r / r0

    # Correct for the shrinking overlap.
    lags = np.arange(r.size)
    r = r * (L / np.maximum(L - lags, 1.0))

    lo = int(np.floor(fs / 400.0))   # smallest lag ~ 40
    hi = int(np.ceil(fs / 65.0))     # largest lag  ~ 247
    lo = max(lo, 1)
    hi = min(hi, r.size // 5)

    if hi <= lo + 2:
        return 100.0

    # Score each lag by its autocorrelation plus a few multiples of it.
    best_lag = lo
    best_score = -1e18
    for lag in range(lo, hi + 1):
        s = 0.0
        w = 1.0
        m = 1
        while m * lag <= hi and m <= 4:
            s += w * r[m * lag]
            w *= 0.5
            m += 1
        # Slight preference for the true period over sub-multiples.
        if s > best_score:
            best_score = s
            best_lag = lag

    # Parabolic refinement on the raw autocorrelation.
    a, b, c = r[best_lag - 1], r[best_lag], r[best_lag + 1]
    denom = a - 2.0 * b + c
    delta = 0.0
    if denom < 0.0:
        delta = 0.5 * (a - c) / denom
        if abs(delta) > 1.0:
            delta = 0.0

    period = best_lag + delta
    f0 = fs / period
    return float(np.clip(f0, 65.0, 400.0))
