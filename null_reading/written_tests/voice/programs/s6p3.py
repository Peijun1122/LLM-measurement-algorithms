import numpy as np


def estimate(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    N = x.size
    fs = 16000.0
    if N < 256:
        return 100.0

    x = x - np.mean(x)
    # Pre-emphasis flattens the spectral tilt before linear prediction.
    y = np.empty(N, dtype=np.float64)
    y[0] = x[0]
    y[1:] = x[1:] - 0.97 * x[:-1]

    # Gaussian weighting centred on the instant where voicing is guaranteed.
    t = np.arange(N, dtype=np.float64)
    win = np.exp(-0.5 * ((t - N / 2.0) / (0.45 * N)) ** 2)
    yw = y * win

    # Autocorrelation method for a short LPC model.
    p = 12
    r = np.empty(p + 1, dtype=np.float64)
    for k in range(p + 1):
        r[k] = np.dot(yw[: N - k], yw[k:])

    # Levinson-Durbin: a[0] = 1, residual e[n] = sum_j a[j] y[n-j].
    a = np.zeros(p + 1, dtype=np.float64)
    a[0] = 1.0
    err = r[0] + 1e-12
    for i in range(1, p + 1):
        acc = r[i]
        for j in range(1, i):
            acc += a[j] * r[i - j]
        kk = float(np.clip(acc / err, -0.999, 0.999))
        newa = a.copy()
        for j in range(1, i):
            newa[j] = a[j] - kk * a[i - j]
        newa[i] = -kk
        a = newa
        err *= (1.0 - kk * kk)
        if err < 1e-12:
            break

    # Inverse filtering: prediction residual, i.e. approximate glottal pulses.
    res = np.convolve(y, a, mode="same")
    res = res - np.mean(res)
    rw = res * win

    # Autocorrelation of the residual via FFT.
    L = 1
    while L < 2 * N:
        L *= 2
    S = np.fft.rfft(rw, L)
    rr = np.fft.irfft(S * np.conj(S), L)[:N]
    rr = rr / (rr[0] + 1e-12)
    lags = np.arange(N, dtype=np.float64)
    rr = rr * (N / np.maximum(N - lags, 1.0))

    lo = max(int(np.floor(fs / 400.0)), p + 2)
    hi = min(int(np.ceil(fs / 65.0)), N // 3)
    if hi <= lo + 2:
        return 100.0

    cand = np.arange(lo, hi + 1)
    score = np.zeros(cand.size, dtype=np.float64)
    for m, wt in ((1, 1.0), (2, 0.6), (3, 0.4), (4, 0.3)):
        idx = m * cand
        ok = idx < rr.size
        score[ok] += wt * rr[idx[ok]]
    # Small bonus for energy at the lag itself (peak sharpness).
    score += 0.15 * rr[cand]

    j = int(np.argmax(score))
    lag = float(cand[j])

    # Guard against picking a multiple of the true period.
    for div in (2, 3):
        c = lag / div
        if lo <= c <= hi:
            ic = int(round(c))
            if rr[ic] > 0.92 * rr[int(round(lag))]:
                lag = float(ic)
                break

    # Parabolic refinement on the autocorrelation.
    i0 = int(round(lag))
    if 1 <= i0 < rr.size - 1:
        a0, b0, c0 = rr[i0 - 1], rr[i0], rr[i0 + 1]
        den = a0 - 2.0 * b0 + c0
        if den < 0.0:
            d = 0.5 * (a0 - c0) / den
            if abs(d) < 1.0:
                lag = i0 + d

    f0 = fs / max(lag, 1e-6)
    return float(np.clip(f0, 65.0, 400.0))
