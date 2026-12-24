import numpy as np
# textbook method: FFT cross-correlation of mean-free windows, three-point Gaussian peak fit
def _sub(C):
    n = C.shape[0]; j, i = np.unravel_index(C.argmax(), C.shape); C = C - C.min() + 1e-9; g = lambda a, b, c: 0. if (a <= 0 or c <= 0 or 2*np.log(b)-np.log(a)-np.log(c) <= 1e-12) else .5*(np.log(c)-np.log(a))/(2*np.log(b)-np.log(a)-np.log(c))
    di, dj = g(C[j, i-1], C[j, i], C[j, (i+1) % n]), g(C[j-1, i], C[j, i], C[(j+1) % n, i]); return (i+n//2) % n-n//2+di, (j+n//2) % n-n//2+dj
def estimate(A, B):
    A, B = A-A.mean(), B-B.mean(); return _sub(np.fft.ifft2(np.conj(np.fft.fft2(A))*np.fft.fft2(B)).real)
