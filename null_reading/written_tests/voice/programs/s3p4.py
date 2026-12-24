import numpy as np


def estimate(x):
    x = np.asarray(x, dtype=np.float64)

    start = 288
    n = 1024
    seg = x[start:start + n].copy()
    seg -= np.mean(seg)

    tau_min = 40
    tau_max = 246
    W = n - tau_max          # integration window length

    a = seg[:W]
    b = seg[:W + tau_max]

    nfft = 2048
    A = np.fft.rfft(a, nfft)
    B = np.fft.rfft(b, nfft)
    r = np.fft.irfft(np.conj(A) * B, nfft)[:tau_max + 1]

    ps = np.empty(n + 1, dtype=np.float64)
    ps[0] = 0.0
    np.cumsum(seg * seg, out=ps[1:])

    ea = ps[W] - ps[0]
    taus = np.arange(0, tau_max + 1)
    eb = ps[W + taus] - ps[taus]

    d = ea + eb - 2.0 * r
    d[0] = 0.0
    d = np.maximum(d, 0.0)

    # Cumulative mean normalized difference function
    cmnd = np.ones(tau_max + 1, dtype=np.float64)
    running = 0.0
    for t in range(1, tau_max + 1):
        running += d[t]
        if running > 1e-20:
            cmnd[t] = d[t] * t / running
        else:
            cmnd[t] = 1.0

    vals = cmnd[tau_min:tau_max + 1]
    thresh = 0.15

    chosen = None
    t = tau_min
    while t < tau_max:
        if cmnd[t] < thresh:
            # descend to the local minimum of this dip
            while t + 1 <= tau_max and cmnd[t + 1] < cmnd[t]:
                t += 1
            chosen = t
            break
        t += 1
    if chosen is None:
        chosen = tau_min + int(np.argmin(vals))

    lag = float(chosen)

    if 1 <= chosen <= tau_max - 1:
        y0 = cmnd[chosen - 1]
        y1 = cmnd[chosen]
        y2 = cmnd[chosen + 1]
        dd = y0 - 2.0 * y1 + y2
        if abs(dd) > 1e-12:
            delta = 0.5 * (y0 - y2) / dd
            if abs(delta) <= 1.0:
                lag += delta

    f0 = 16000.0 / lag
    if f0 < 65.0:
        f0 = 65.0
    elif f0 > 400.0:
        f0 = 400.0
    return float(f0)
