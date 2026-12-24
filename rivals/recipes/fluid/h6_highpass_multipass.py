import numpy as np, os
from importlib.util import spec_from_file_location as _s, module_from_spec as _m
# the same two-pass correlation after the usual background removal of the field: subtract a wide blur, clip at zero
_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "h2_multipass_cc.py"); _sp = _s("h2", _p); h2 = _m(_sp); _sp.loader.exec_module(h2)
def estimate(A, B):
    k = np.fft.fftfreq(A.shape[0]); g = np.exp(-2*(np.pi*4*k)**2); f = lambda I: np.maximum(I-np.fft.ifft2(np.fft.fft2(I)*np.outer(g, g)).real, 0); return h2.estimate(f(A), f(B))
