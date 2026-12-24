import numpy as np

def estimate(x):
    x = np.asarray(x, dtype=float)
    fs = 16000.0
    N = len(x)

    # Remove DC and linear trend (rumble / slow drift).
    t = np.arange(N, dtype=float) - N / 2.0
    tm = t.mean()
    xm = x.mean()
    slope = np.dot(t - tm, x - xm) / np.dot(t - tm, t - tm)
    x = x - xm - slope * (t - tm)

    # Hann frame centered on the requested moment (sample 800).
    frame_len = 1024
    center = 800
    start = center - frame_len // 2
    frame = x[start:start + frame_len] * np.hanning(frame_len)

    nfft = 4096
    spec = np.fft.rfft(frame, nfft)
    mag = np.abs(spec)
    logmag = np.log(mag + 1e-8)
    df = fs / nfft

    # Smooth log-spectral envelope (~180 Hz) and keep positive residual peaks.
    width = int(round(180.0 / df))
    if width % 2 == 0:
        width += 1
    pad = width // 2
    kernel = np.ones(width) / width
    smooth = np.convolve(np.pad(logmag, pad, mode='edge'), kernel, mode='valid')
    smooth = smooth[:len(logmag)]

    residual = logmag - smooth
    w = np.maximum(residual, 0.0)
    w = np.minimum(w, 2.0)          # prevent a single huge peak dominating

    def comb_score(f):
        s = 0.0
        sw = 0.0
        k = 1
        while k <= 12 and k * f <= 3200.0:
            idx = int(round((k * f) / df))
            rad = 2
            lo = max(0, idx - rad)
            hi = min(len(w), idx + rad + 1)
            val = float(np.max(w[lo:hi])) if hi > lo else 0.0
            wk = 1.0 / k
            s += wk * val
            sw += wk
            k += 1
        return s / sw if sw > 0.0 else 0.0

    grid = np.arange(65.0, 400.0001, 0.5)
    scores = np.array([comb_score(float(f)) for f in grid])
    i = int(np.argmax(scores))
    fbest = float(grid[i])

    # Parabolic interpolation around the best comb alignment.
    if 0 < i < len(grid) - 1:
        y0, y1, y2 = scores[i - 1], scores[i], scores[i + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            if -0.5 < delta < 0.5:
                fbest += delta * 0.5

    return float(np.clip(fbest, 65.0, 400.0))
