import numpy as np
from scipy import signal

def estimate(x):
    fs = 16000.0
    v = np.asarray(x, dtype=float).ravel()
    if v.size < 64:
        return 100.0
    v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    v = v - np.mean(v)

    # Band-limit to retain voiced harmonics while suppressing rumble/hiss.
    try:
        sos = signal.butter(
            2,
            [50.0 / (fs / 2.0), 2200.0 / (fs / 2.0)],
            btype="bandpass",
            output="sos",
        )
        v = signal.sosfiltfilt(sos, v)
    except Exception:
        pass

    # Local segment centred on sample 800 of x.
    center = 800 if v.size >= 800 else v.size // 2
    N = min(1000, v.size)
    start = int(np.clip(center - N // 2, 0, v.size - N))
    seg = v[start:start + N]
    seg = seg - np.mean(seg)

    maxlag = int(np.floor(fs / 65.0))
    maxlag = min(maxlag, N // 3)
    W = N - maxlag
    if W < 32:
        return 100.0

    base = seg[:W]
    e0 = float(np.dot(base, base)) + 1e-12

    r = np.zeros(maxlag + 1, dtype=float)
    for tau in range(1, maxlag + 1):
        other = seg[tau:tau + W]
        den = np.sqrt(e0 * (float(np.dot(other, other)) + 1e-12)) + 1e-12
        val = float(np.dot(base, other)) / den
        r[tau] = np.clip(val, -1.0, 1.0)

    lmin = int(np.ceil(fs / 400.0))
    lmax = maxlag
    if lmax < lmin:
        return 100.0

    taus = np.arange(lmin, lmax + 1)
    scores = np.full(taus.shape, -2.0, dtype=float)
    weights = (1.0, 0.5, 0.25, 0.125)

    for i, tau in enumerate(taus):
        vals = []
        ws = []
        for m, w in zip(range(1, 5), weights):
            lag = m * tau
            if lag > maxlag:
                break
            vals.append(r[lag])
            ws.append(w)
        if vals:
            scores[i] = float(np.average(vals, weights=ws))

    imax = int(np.argmax(scores))
    best_idx = imax

    local = []
    for i in range(1, len(scores) - 1):
        if scores[i] >= scores[i - 1] and scores[i] >= scores[i + 1] and scores[i] > 0.0:
            local.append(i)
    if len(scores) >= 2:
        if scores[0] >= scores[1] and scores[0] > 0.0:
            local.append(0)
        if scores[-1] >= scores[-2] and scores[-1] > 0.0:
            local.append(len(scores) - 1)

    local = np.unique(local)
    if local.size > 0:
        loc_scores = scores[local]
        mx = float(np.max(loc_scores))
        threshold = mx - 0.03
        cand = local[loc_scores >= threshold]
        if cand.size > 0:
            best_idx = int(cand[0])

    tau_int = int(taus[best_idx])

    # Parabolic refinement of the peak using the autocorrelation itself.
    if 1 <= tau_int < maxlag:
        y0 = r[tau_int - 1]
        y1 = r[tau_int]
        y2 = r[tau_int + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            delta = float(np.clip(delta, -0.5, 0.5))
        else:
            delta = 0.0
    else:
        delta = 0.0

    tau = tau_int + delta
    if tau <= 0.0 or not np.isfinite(tau):
        return 100.0

    f0 = fs / tau
    if not np.isfinite(f0):
        return 100.0
    return float(np.clip(f0, 65.0, 400.0))
