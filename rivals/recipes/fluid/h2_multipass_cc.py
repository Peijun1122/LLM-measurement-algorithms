import numpy as np
# common practice: second pass on windows re-cut by the integer displacement, zero-normalised correlation over the overlap, Gaussian peak fit
from importlib.util import spec_from_file_location as _s, module_from_spec as _m
import os
_sp = _s("h1", os.path.join(os.path.dirname(os.path.abspath(__file__)), "h1_fft_cc_gauss.py")); h1 = _m(_sp); _sp.loader.exec_module(h1)
def estimate(A, B):
    u, v = h1.estimate(A, B); n = A.shape[0]; iu, iv = int(np.clip(round(u), -14, 14)), int(np.clip(round(v), -14, 14)); m = 4; C = np.zeros((2*m+1, 2*m+1))
    for dj in range(-m, m+1):
        for di in range(-m, m+1):
            a, b = iu+di, iv+dj; P = A[max(0, -b):n-max(0, b), max(0, -a):n-max(0, a)]; Q = B[max(0, b):n-max(0, -b), max(0, a):n-max(0, -a)]; P, Q = P-P.mean(), Q-Q.mean(); C[dj+m, di+m] = (P*Q).sum()/np.sqrt((P*P).sum()*(Q*Q).sum()+1e-9)
    x, y = h1._sub(np.pad(C, 1, constant_values=C.min())); c = C.shape[0]+2; j, i = np.unravel_index(C.argmax(), C.shape); fx, fy = x-round(x), y-round(y); return iu+i-m+fx, iv+j-m+fy
