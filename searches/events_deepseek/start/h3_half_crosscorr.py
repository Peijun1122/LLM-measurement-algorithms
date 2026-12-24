import numpy as np
# phase correlation between the first-half and second-half event images
def estimate(x, y, t, p):
    H = lambda k: np.histogram2d(y[k], x[k], bins=64, range=[[-32, 32], [-32, 32]])[0]
    w = np.outer(np.hanning(64), np.hanning(64)); A, B = H(t < 0)*w, H(t >= 0)*w
    F = np.fft.fft2(B)*np.conj(np.fft.fft2(A)); C = np.fft.ifft2(F/(np.abs(F)+1e-9)).real
    j, i = np.unravel_index(C.argmax(), C.shape); j, i = (j+32) % 64-32, (i+32) % 64-32
    d = t[t >= 0].mean()-t[t < 0].mean()
    return i/d, j/d
