import numpy as np
# iterative Lucas-Kanade from zero, bilinear warping, one scale
def estimate(A, B):
    n = A.shape[0]; y, x = np.mgrid[3:n-3, 3:n-3]; Gy, Gx = np.gradient(A); gx, gy = Gx[3:-3, 3:-3], Gy[3:-3, 3:-3]; H = np.array([[(gx*gx).sum(), (gx*gy).sum()], [(gx*gy).sum(), (gy*gy).sum()]])+1e-6*np.eye(2); u = v = 0.
    for _ in range(12):
        a, b = np.clip(x+u, 0, n-1.001), np.clip(y+v, 0, n-1.001); i, j = a.astype(int), b.astype(int); p, q = a-i, b-j; I = B[j, i]*(1-p)*(1-q)+B[j, i+1]*p*(1-q)+B[j+1, i]*(1-p)*q+B[j+1, i+1]*p*q; e = A[3:-3, 3:-3]-I; d = np.linalg.solve(H, [(gx*e).sum(), (gy*e).sum()]); u += d[0]; v += d[1]
    return u, v
