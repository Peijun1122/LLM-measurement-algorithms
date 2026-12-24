import numpy as np
from scipy.signal import butter, sosfiltfilt, lfilter
from scipy.linalg import solve_toeplitz


def estimate(x):
    x = np.asarray(x, dtype=float)
    fs = 16000.0
    N = len(x)

    # Detrend: remove offset and slow drift.
    t = np.arange(N, dtype=float)
    A = np.vstack([t, np.ones(N)]).T
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    x = x - A @ coef

    # Band-pass: kill rumble and high-frequency hiss/mic colour.
    lo = 60.0 / (fs / 2.0)
    hi = 3400.0 / (fs / 2.0)
    sos = butter(4, [lo, hi], btype='band', output='sos')
    y = sosfiltfilt(sos, x)

    # Pre-emphasis balances the low-frequency tilt of voiced speech.
    y = np.append(y[0], y[1:] - 0.95 * y[:-1])

    # LPC analysis frame centered on sample 800.
    L = 640
    s = 800 - L // 2
    frame = y[s:s + L] * np.hamming(L)
    p = 14

    # Biased autocorrelation (positive definite) and Levinson solve.
    r = np.zeros(p + 1)
    for k in range(p + 1):
        r[k] = np.dot(frame[:L - k], frame[k:]) / L
    r[0] *= 1.0001  # tiny ridge for numerical stability
    a_tail = solve_toeplitz(r[:p], -r[1:p + 1])
    a = np.concatenate(([1.0], a_tail))

    # Inverse filter over a longer centered segment to expose the pulse train.
    seg_len = 768
    s2 = max(0, 800 - seg_len // 2)
    seg = y[s2:s2 + seg_len]
    res = lfilter(a, [1.0], seg)

    # Taper edges so frame truncation does not bias the autocorrelation.
    w = np.ones(seg_len)
    tap = 64
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(tap) / tap))
    w[:tap] = ramp
    w[-tap:] = ramp[::-1]
    res = res * w
    res = res - np.mean(res)

    # Normalized autocorrelation over plausible pitch lags (65-400 Hz).
    tmin, tmax = 40, 246
    M = len(res)
    corr = np.full(tmax + 1, -1.0)
    for tau in range(tmin, tmax + 1):
        u = res[:M - tau]
        v = res[tau:]
        den = np.sqrt(np.dot(u, u) * np.dot(v, v))
        if den > 1e-12:
            corr[tau] = np.dot(u, v) / den

    best_tau = tmin + int(np.argmax(corr[tmin:tmax + 1]))
    best_val = corr[best_tau]

    # Octave guard: prefer a strong half-lag local peak (avoids 2*period picks).
    for _ in range(2):
        half = best_tau // 2
        if half < tmin:
            break
        lo_i = max(tmin, half - 2)
        hi_i = min(tmax, half + 2)
        j = lo_i + int(np.argmax(corr[lo_i:hi_i + 1]))
        is_peak = ((j == tmin or corr[j] >= corr[j - 1]) and
                   (j == tmax or corr[j] >= corr[j + 1]))
        if corr[j] > 0.0 and corr[j] >= 0.82 * best_val and is_peak:
            best_tau, best_val = j, corr[j]
            continue
        break

    # Sub-sample parabolic interpolation of the chosen autocorrelation peak.
    tau_est = float(best_tau)
    if tmin < best_tau < tmax:
        y0, y1, y2 = corr[best_tau - 1], corr[best_tau], corr[best_tau + 1]
        d = y0 - 2.0 * y1 + y2
        if abs(d) > 1e-12:
            delta = 0.5 * (y0 - y2) / d
            if -0.5 < delta < 0.5:
                tau_est = best_tau + delta

    f0 = fs / tau_est
    return float(np.clip(f0, 65.0, 400.0))
