import numpy as np
from scipy.signal import butter, sosfiltfilt

def estimate(x):
    x = np.asarray(x, dtype=float)
    fs = 16000.0
    x = x - np.mean(x)

    # Zero-phase band-pass: remove DC/rumble and high-frequency hiss/mic color.
    sos = butter(4, [45.0 / (fs / 2.0), 1600.0 / (fs / 2.0)],
                 btype='band', output='sos')
    y = sosfiltfilt(sos, x)

    # Analysis window centered around sample 800, with room for lags.
    start = 300
    W = 750
    tau_max = 260

    # YIN difference function.
    d = np.zeros(tau_max + 1)
    for tau in range(1, tau_max + 1):
        diff = y[start:start + W] - y[start + tau:start + tau + W]
        d[tau] = np.dot(diff, diff) / W

    # Cumulative mean normalized difference.
    dnorm = np.zeros(tau_max + 1)
    cum = 0.0
    for tau in range(1, tau_max + 1):
        cum += d[tau]
        dnorm[tau] = (d[tau] * tau / cum) if cum > 0.0 else 1.0

    # Search 65-400 Hz.
    tau_min = 40                 # 400 Hz
    tau_hi = min(247, tau_max)   # 65 Hz
    threshold = 0.15

    # First local minimum below threshold avoids subharmonic (2*period) picks.
    cand = None
    for tau in range(tau_min, tau_hi + 1):
        if (dnorm[tau] < threshold and
                dnorm[tau] <= dnorm[tau - 1] and
                dnorm[tau] <= dnorm[tau + 1]):
            cand = tau
            break

    if cand is None:
        cand = tau_min + int(np.argmin(dnorm[tau_min:tau_hi + 1]))
    else:
        while cand + 1 <= tau_hi and dnorm[cand + 1] < dnorm[cand]:
            cand += 1
        while cand - 1 >= tau_min and dnorm[cand - 1] < dnorm[cand]:
            cand -= 1

    # Parabolic interpolation of the minimum for sub-sample period.
    tau_est = float(cand)
    if 1 < cand < tau_max:
        y0, y1, y2 = dnorm[cand - 1], dnorm[cand], dnorm[cand + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            if -0.5 < delta < 0.5:
                tau_est = cand + delta

    f0 = fs / tau_est
    return float(np.clip(f0, 65.0, 400.0))
