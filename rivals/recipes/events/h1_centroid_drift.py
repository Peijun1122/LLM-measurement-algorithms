import numpy as np
def estimate(x, y, t, p):
    s = t - t.mean(); d = (s*s).sum() + 1e-12
    return (s*x).sum()/d, (s*y).sum()/d
