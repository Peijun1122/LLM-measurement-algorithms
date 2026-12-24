import numpy as np
def estimate(x):
    """YIN: cumulative mean normalised difference function of the central samples, first dip below 0.15, otherwise the lowest value."""
    x = np.asarray(x, float) - np.mean(x); W, T = 800, 260; a = (len(x) - W - T) // 2; d = np.array([np.sum((x[a:a + W] - x[a + t:a + t + W]) ** 2) for t in range(T)]); c = np.ones(T); c[1:] = d[1:] * np.arange(1, T) / (np.cumsum(d[1:]) + 1e-12); t = 40
    while t < 247:
        if c[t] < .15:
            while t + 1 < 247 and c[t + 1] < c[t]: t += 1
            break
        t += 1
    else: t = 40 + int(np.argmin(c[40:247]))
    s = .5 * (c[t - 1] - c[t + 1]) / (c[t - 1] - 2 * c[t] + c[t + 1] + 1e-12); return float(16000. / (t + np.clip(s, -.5, .5)))
