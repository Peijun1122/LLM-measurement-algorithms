import numpy as np
# phase-only correlation with a Hann taper and a centroid peak
def estimate(A, B):
    n = A.shape[0]; w = np.outer(np.hanning(n), np.hanning(n)); F = np.conj(np.fft.fft2((A-A.mean())*w))*np.fft.fft2((B-B.mean())*w); C = np.fft.fftshift(np.fft.ifft2(F/(np.abs(F)+1e-9)).real); j, i = np.unravel_index(C.argmax(), C.shape)
    j0, i0 = max(j-1, 0), max(i-1, 0); P = np.maximum(C[j0:j+2, i0:i+2], 0); y, x = np.mgrid[j0:j0+P.shape[0], i0:i0+P.shape[1]]; s = P.sum()+1e-12; return (P*x).sum()/s-n//2, (P*y).sum()/s-n//2


def _central(f, n):
    def g(A, B, G): k = (128 - n) // 2; return f(A[k:k + n, k:k + n], B[k:k + n, k:k + n])
    return g
estimate = _central(estimate, 48)
