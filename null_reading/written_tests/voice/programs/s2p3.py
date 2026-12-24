import numpy as np

def estimate(x):
    fs = 16000.0
    seg = np.asarray(x, dtype=float)[400:1200]
    seg = seg - np.mean(seg)
    seg = seg * np.hanning(seg.size)

    N = 8192
    buf = np.zeros(N)
    buf[:seg.size] = seg

    mag = np.abs(np.fft.rfft(buf))
    logmag = np.log(np.maximum(mag, 1e-9))

    df = fs / N
    b_lo = int(np.ceil(65.0 / df))
    b_hi = int(np.floor(400.0 / df))
    nb = mag.size

    best_b, best_s = b_lo, -1e18
    for b in range(b_lo, b_hi + 1):
        s = 0.0
        ok = 0
        for k in range(1, 6):
            kb = k * b
            if kb >= nb:
                break
            s += logmag[kb]
            ok += 1
        if ok:
            s /= ok
            if s > best_s:
                best_s = s
                best_b = b

    # parabolic interpolation around best bin
    if 1 <= best_b < nb - 1:
        s0 = logmag[best_b - 1] + logmag[2 * (best_b - 1)] * 0
        a = 0.0
        # simple 3-point parabola on the harmonic-sum score
        def score(bb):
            t = 0.0
            c = 0
            for k in range(1, 6):
                kb = k * bb
                if kb < nb:
                    t += logmag[kb]
                    c += 1
            return t / c if c else -1e18
        sm, s0x, sp = score(best_b - 1), score(best_b), score(best_b + 1)
        denom = (sm - 2 * s0x + sp)
        delta = 0.5 * (sm - sp) / denom if denom != 0 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
        return (best_b + delta) * df

    return best_b * df
