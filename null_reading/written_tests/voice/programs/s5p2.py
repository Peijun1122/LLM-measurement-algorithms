import numpy as np

def estimate(x):
    fs = 16000.0
    v = np.asarray(x, dtype=float).ravel()
    v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    n_total = v.size
    if n_total < 64:
        return 100.0
    v = v - np.mean(v)

    center = 800 if n_total >= 800 else n_total // 2
    L = min(1024, n_total)
    start = int(np.clip(center - L // 2, 0, n_total - L))
    seg = v[start:start + L] * np.hanning(L)

    nfft = 8192
    S = np.fft.rfft(seg, nfft)
    P = S.real * S.real + S.imag * S.imag
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)

    flo, fhi = 60.0, 3200.0
    mask = (freqs >= flo) & (freqs <= fhi)
    fb = freqs[mask]
    Pb = P[mask] + 1e-12
    logP = np.log(Pb)
    nfb = fb.size
    if nfb < 8:
        return 100.0

    Kmax = 40

    def interp_log(fq):
        idx = np.searchsorted(fb, fq)
        idx = np.clip(idx, 1, nfb - 1)
        f0v = fb[idx - 1]
        f1v = fb[idx]
        w = (fq - f0v) / (f1v - f0v + 1e-12)
        return logP[idx - 1] + w * (logP[idx] - logP[idx - 1])

    def score(c):
        c = np.atleast_1d(np.asarray(c, dtype=float))
        n = c.size
        sh = np.zeros(n); ch = np.zeros(n)
        so = np.zeros(n); co = np.zeros(n)
        for k in range(1, Kmax + 1):
            fh = k * c
            m = (fh >= flo) & (fh <= fhi)
            if np.any(m):
                vals = interp_log(fh[m])
                sh[m] += vals
                ch[m] += 1.0
            fo = (k - 0.5) * c
            mo = (fo >= flo) & (fo <= fhi)
            if np.any(mo):
                vals = interp_log(fo[mo])
                so[mo] += vals
                co[mo] += 1.0
        out = np.full(n, -1e9)
        ok = (ch > 0) & (co > 0)
        out[ok] = sh[ok] / ch[ok] - so[ok] / co[ok]
        return out

    coarse = np.arange(65.0, 400.0 + 1e-9, 0.5)
    sc = score(coarse)
    best = float(coarse[int(np.argmax(sc))])

    fine_lo = max(65.0, best - 1.0)
    fine_hi = min(400.0, best + 1.0)
    fine = np.arange(fine_lo, fine_hi + 1e-9, 0.02)
    scf = score(fine)
    best_f = float(fine[int(np.argmax(scf))])

    if not np.isfinite(best_f):
        return 100.0
    return float(np.clip(best_f, 65.0, 400.0))
