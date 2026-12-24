import numpy as np
# cross-correlation peak without sub-pixel fit
def estimate(A, B):
    n = A.shape[0]; C = np.fft.ifft2(np.conj(np.fft.fft2(A-A.mean()))*np.fft.fft2(B-B.mean())).real; j, i = np.unravel_index(C.argmax(), C.shape); return (i+n//2) % n-n//2, (j+n//2) % n-n//2
