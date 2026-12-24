import numpy as np

def estimate(x):
    if isinstance(x, dict):
        x = x.get('x', x)
    x = np.asarray(x, dtype=np.float64).ravel()
    fs = 16000.0
    n = x.size
    fmin, fmax = 65.0, 400.0

    lag_min = int(np.floor(fs / fmax))   # 40 samples
    lag_max = int(np.ceil(fs / fmin))    # 247 samples

    W = 512
    L = W + lag_max
    if n >= L:
        start = (n - L) // 2
        frame = x[start:start + L]
    else:
        frame = x
        W = max(64, n - lag_max)
        if W < 32:
            return 100.0

    d = np.zeros(lag_max + 1, dtype=np.float64)
    ref = frame[:W]
    for tau in range(1, lag_max + 1):
        diff = ref - frame[tau:tau + W]
        d[tau] = np.dot(diff, diff)

    cmnd = np.ones(lag_max + 1, dtype=np.float64)
    running = 0.0
    for tau in range(1, lag_max + 1):
        running += d[tau]
        if running > 1e-12:
            cmnd[tau] = d[tau] * tau / running
        else:
            cmnd[tau] = 1.0

    tau0 = None
    lo = max(lag_min, 2)
    hi = min(lag_max, len(cmnd) - 2)
    for tau in range(lo, hi + 1):
        if (cmnd[tau] <= cmnd[tau - 1] and
                cmnd[tau] <= cmnd[tau + 1] and
                cmnd[tau] < 0.25):
            tau0 = tau
            break

    if tau0 is None:
        seg = cmnd[lag_min:lag_max + 1]
        tau0 = lag_min + int(np.argmin(seg))

    tau = float(tau0)
    if 1 < tau0 < lag_max:
        a = d[tau0 - 1]
        b = d[tau0]
        c = d[tau0 + 1]
        denom = a - 2.0 * b + c
        if abs(denom) > 1e-12:
            shift = 0.5 * (a - c) / denom
            if -1.0 < shift < 1.0:
                tau = tau0 + shift

    f = fs / tau
    if f < fmin:
        f = fmin
    elif f > fmax:
        f = fmax
    return float(f)
