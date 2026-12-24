import numpy as np
# one plane t = a x + b y + c over the latest-timestamp surface; normal-flow inversion v = g/|g|^2
def estimate(x, y, t, p):
    S = np.full((64, 64), np.nan); S[(y+32).astype(int).clip(0, 63), (x+32).astype(int).clip(0, 63)] = t
    b, a = np.nonzero(~np.isnan(S)); s = S[b, a]
    A = np.c_[a-31.5, b-31.5, np.ones(len(a))]; g = np.linalg.lstsq(A, s, rcond=None)[0][:2]
    return g/(g@g + 1e-12)
