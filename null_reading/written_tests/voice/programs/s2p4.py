import numpy as np

def estimate(x):
    fs = 16000.0
    seg = np.asarray(x, dtype=float)[200:1200]
    seg = seg - np.mean(seg)

    W = 600
    lo = int(round(fs / 400.0))
    hi = int(round(fs / 65.0))
    hi = min(hi, seg.size - W)

    d = np.zeros(hi + 1)
    for tau in range(1, hi + 1):
        diff = seg[:W] - seg[tau:tau + W]
        d[tau] = np.dot(diff, diff)

    cmnd = np.ones(hi + 1)
    run = 0.0
    for tau in range(1, hi + 1):
        run += d[tau]
        cmnd[tau] = d[tau] * tau / run if run > 0 else 1.0

    thresh = 0.15
    tau = -1
    for t in range(lo, hi):
        if cmnd[t] < thresh and cmnd[t] <= cmnd[t + 1]:
            tau = t
            break
    if tau < 0:
        candidates = np.arange(lo, hi + 1)
        tau = int(candidates[np.argmin(cmnd[lo:hi + 1])])

    # parabolic refinement on cmnd
    if 1 <= tau < hi:
        a, b, c = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
        denom = a - 2 * b + c
        if denom != 0:
            delta = 0.5 * (a - c) / denom
            tau = tau + float(np.clip(delta, -0.5, 0.5))

    return fs / float(tau)
