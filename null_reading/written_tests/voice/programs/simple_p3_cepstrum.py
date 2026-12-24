import numpy as np
def estimate(x):
    """Real cepstrum of the Hann-windowed frame, highest value between the lags of 400 and 65 Hz, parabola through the peak."""
    y = (x - np.mean(x)) * np.hanning(len(x)); S = np.log(np.abs(np.fft.rfft(y, 4096)) + 1e-6 * (np.abs(y).sum() + 1e-9)); c = np.fft.irfft(S)[:300] * (1 + .004 * np.arange(300)); k = 40 + int(np.argmax(c[40:247])); s = .5 * (c[k - 1] - c[k + 1]) / (c[k - 1] - 2 * c[k] + c[k + 1] - 1e-12); return float(16000. / (k + np.clip(s, -.5, .5)))
