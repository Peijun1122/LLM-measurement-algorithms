import numpy as np
# standard practice: multi-pass cross-correlation with window refinement, 48 -> 32 -> 24 pixels around the centre, window offset, normalised correlation, Gaussian peak fit
def _fit(C):
    j, i = np.unravel_index(C.argmax(), C.shape); n = C.shape[0]; g = lambda a, b, c: 0. if min(a, b, c) <= 0 or 2*np.log(b)-np.log(a)-np.log(c) <= 1e-12 else .5*(np.log(c)-np.log(a))/(2*np.log(b)-np.log(a)-np.log(c)); D = C-C.min()+1e-6
    return i+(g(D[j, i-1], D[j, i], D[j, i+1]) if 0 < i < n-1 else 0.), j+(g(D[j-1, i], D[j, i], D[j+1, i]) if 0 < j < n-1 else 0.)
def zncc(A, B, w, cu, cv, m):
    n = A.shape[0]; h = w//2; c = n//2; C = np.full((2*m+1, 2*m+1), -1.); P = A[c-h:c+h, c-h:c+h]; P = P-P.mean(); s = np.sqrt((P*P).sum())+1e-9
    for j in range(-m, m+1):
        for i in range(-m, m+1):
            y, x = c-h+cv+j, c-h+cu+i
            if y < 0 or x < 0 or y+w > n or x+w > n: continue
            Q = B[y:y+w, x:x+w]; Q = Q-Q.mean(); C[j+m, i+m] = (P*Q).sum()/(s*np.sqrt((Q*Q).sum())+1e-9)
    return C
def estimate(A, B):
    a, b = A-A.mean(), B-B.mean(); n = A.shape[0]; F = np.fft.ifft2(np.conj(np.fft.fft2(a))*np.fft.fft2(b)).real; j, i = np.unravel_index(F.argmax(), F.shape); u, v = (i+n//2) % n-n//2, (j+n//2) % n-n//2
    for w, m in ((32, 4), (24, 3)): u, v = int(np.clip(u, -8, 8)), int(np.clip(v, -8, 8)); x, y = _fit(zncc(A, B, w, u, v, m)); fu, fv = u+x-m, v+y-m; u, v = round(fu), round(fv)
    return fu, fv


def _central(f, n):
    def g(A, B, G): k = (128 - n) // 2; return f(A[k:k + n, k:k + n], B[k:k + n, k:k + n])
    return g
estimate = _central(estimate, 48)
