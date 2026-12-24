import numpy as np

def estimate(x):
    fs = 16000.0
    v = np.asarray(x, dtype=float).ravel()
    v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    n_total = v.size
    if n_total < 128:
        return 100.0
    v = v - np.mean(v)

    center = 800 if n_total >= 800 else n_total // 2
    L = min(512, n_total)
    start = int(np.clip(center - L // 2, 0, n_total - L))
    seg = v[start:start + L]
    w = np.hanning(L)
    seg = (seg - np.mean(seg)) * w

    nfft = 8192
    S = np.fft.rfft(seg, nfft)
    mag = np.abs(S)
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)

    flo, fhi = 60.0, 3600.0
    m = (freqs >= flo) & (freqs <= fhi)
    idxs = np.nonzero(m)[0]
    if idxs.size < 5:
        return 100.0
    sub = mag[idxs]
    mx = float(np.max(sub))
    if mx <= 0.0 or not np.isfinite(mx):
        return 100.0
    floor = float(np.median(sub)) + 1e-12

    # Local maxima with parabolic frequency refinement
    peaks_f = []
    peaks_a = []
    for j in range(1, idxs.size - 1):
        a0, a1, a2 = sub[j - 1], sub[j], sub[j + 1]
        if a1 >= a0 and a1 >= a2 and a1 > 0.03 * mx:
            l0, l1, l2 = np.log(a0 + 1e-12), np.log(a1 + 1e-12), np.log(a2 + 1e-12)
            den = l0 - 2.0 * l1 + l2
            delta = 0.0
            if abs(den) > 1e-12:
                delta = 0.5 * (l0 - l2) / den
                delta = float(np.clip(delta, -0.5, 0.5))
            fpk = freqs[idxs[j]] + delta * (fs / nfft)
            apk = a1
            peaks_f.append(fpk)
            peaks_a.append(apk)

    if len(peaks_f) < 2:
        return 100.0

    peaks_f = np.asarray(peaks_f)
    peaks_a = np.asarray(peaks_a)

    # Merge peaks closer than ~15 Hz, keep stronger
    order = np.argsort(-peaks_a)
    keep_f = []
    keep_a = []
    for i in order:
        f = peaks_f[i]
        if all(abs(f - kf) > 15.0 for kf in keep_f):
            keep_f.append(f)
            keep_a.append(peaks_a[i])
        if len(keep_f) >= 28:
            break
    pf = np.asarray(keep_f)
    pa = np.asarray(keep_a)
    if pf.size < 2:
        return 100.0

    wts = np.sqrt(pa / mx) + 0.05
    wts = wts / np.sum(wts)

    # Candidate fundamentals from strong partials divided by harmonic numbers
    cand = []
    strong = np.argsort(-pa)[:16]
    for i in strong:
        f = pf[i]
        for h in range(1, 9):
            c = f / h
            if 65.0 <= c <= 400.0:
                cand.append(c)
    if not cand:
        return 100.0
    cand = np.sort(np.asarray(cand))
    dedup = [cand[0]]
    for c in cand[1:]:
        if c - dedup[-1] > 0.4:
            dedup.append(c)
    cand = np.asarray(dedup)

    FMAX = 3000.0

    def mismatch(f0):
        H = int(np.floor(FMAX / f0))
        H = max(1, min(H, 24))
        ks = np.arange(1, H + 1, dtype=float)
        pred = ks * f0

        D = np.abs(pred[:, None] - pf[None, :])
        nearest = np.min(D, axis=1)
        pk_w = 1.0 / np.sqrt(ks)
        pk_w = pk_w / np.sum(pk_w)
        pred_cost = float(np.sum(pk_w * np.minimum(nearest / f0, 0.5)))

        kk = np.maximum(1.0, np.round(pf / f0))
        resid = np.abs(pf - kk * f0)
        obs_cost = float(np.sum(wts * np.minimum(resid / f0, 0.5)))
        return pred_cost + obs_cost

    costs = np.array([mismatch(c) for c in cand])
    best_i = int(np.argmin(costs))
    order = np.argsort(costs)[:5]

    best_f = cand[best_i]
    best_cost = float(costs[best_i])

    for bi in order:
        f0 = float(cand[bi])
        for _ in range(3):
            kk = np.round(pf / f0)
            ok = (kk >= 1.0) & (np.abs(pf - kk * f0) < 0.20 * f0)
            if np.sum(ok) < 2:
                break
            k_o = kk[ok]
            f_o = pf[ok]
            w_o = wts[ok] / np.maximum(k_o, 1.0)
            den = float(np.sum(w_o * k_o * k_o))
            if den <= 1e-12:
                break
            f_new = float(np.sum(w_o * k_o * f_o) / den)
            if not np.isfinite(f_new):
                break
            f0 = float(np.clip(f_new, 65.0, 400.0))
        c = mismatch(f0)
        if c < best_cost:
            best_cost = c
            best_f = f0

    if not np.isfinite(best_f):
        return 100.0
    return float(np.clip(best_f, 65.0, 400.0))
