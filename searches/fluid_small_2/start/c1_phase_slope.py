import numpy as np
# idea: Fourier phase-slope registration: robust least-squares fit of the linear phase of the centre-windowed cross-spectrum, iterated with warping
from scipy import ndimage as nd

def _p3(l, m, r):
    d = l - 2*m + r
    return 0.0 if d >= 0 else float(np.clip(0.5*(l - r)/d, -0.5, 0.5))

def _init(A, B, s=8.0, R=8):
    n, m = A.shape
    y, x = np.mgrid[:n, :m]
    w = np.exp(-((x-(m-1)/2)**2 + (y-(n-1)/2)**2)/(2*s*s))
    a = (A - A.mean())*w; b = B - B.mean()
    c = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a))*np.fft.fft2(b)).real)
    S = c[n//2-R:n//2+R+1, m//2-R:m//2+R+1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    i = min(max(i, 1), 2*R-1); j = min(max(j, 1), 2*R-1)
    return j-R+_p3(S[i, j-1], S[i, j], S[i, j+1]), i-R+_p3(S[i-1, j], S[i, j], S[i+1, j])

def estimate(A, B):
    A = np.asarray(A, float); B = np.asarray(B, float)
    n, m = A.shape
    Y, X = np.mgrid[:n, :m].astype(float)
    w = np.exp(-((X-(m-1)/2)**2 + (Y-(n-1)/2)**2)/(2*7.0**2))
    ky = np.fft.fftfreq(n)[:, None]*np.ones((1, m)); kx = np.ones((n, 1))*np.fft.fftfreq(m)[None, :]
    FA = np.fft.fft2((A-(w*A).sum()/w.sum())*w)
    u, v = _init(A, B)
    for it in range(8):
        bw = nd.map_coordinates(B, [Y+v, X+u], order=3, mode='nearest')
        C = np.conj(FA)*np.fft.fft2((bw-(w*bw).sum()/w.sum())*w)
        km = 0.15 if it < 2 else 0.3
        sel = (np.abs(kx) <= km) & (np.abs(ky) <= km) & ((kx != 0) | (ky != 0))
        ph = np.angle(C[sel]); q0 = np.abs(C[sel]); q = q0.copy()
        KX = 2*np.pi*kx[sel]; KY = 2*np.pi*ky[sel]
        for _ in range(3):
            M = np.array([[(q*KX*KX).sum(), (q*KX*KY).sum()], [(q*KX*KY).sum(), (q*KY*KY).sum()]])
            rhs = -np.array([(q*KX*ph).sum(), (q*KY*ph).sum()])
            du, dv = np.linalg.solve(M + 1e-12*np.eye(2), rhs)
            e = np.angle(np.exp(1j*(ph + KX*du + KY*dv)))
            q = q0/(1+(e/0.5)**2)
        du, dv = np.clip([du, dv], -1, 1)
        u += du; v += dv
        if abs(du) + abs(dv) < 1e-4:
            break
    return float(u), float(v)
