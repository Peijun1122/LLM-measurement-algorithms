import numpy as np, os
from scipy.ndimage import map_coordinates
from importlib.util import spec_from_file_location as _s, module_from_spec as _m
# professional practice: iterative multigrid with image deformation (WIDIM): a 3x3 grid of 24-pixel windows gives a velocity field, both images are deformed symmetrically, the centre is corrected until it settles
_sp = _s("h7", os.path.join(os.path.dirname(os.path.abspath(__file__)), "h7_multigrid.py")); h7 = _m(_sp); _sp.loader.exec_module(h7); N = 48; Y, X = np.mgrid[0:N, 0:N].astype(float); C = (12, 24, 36)
def _cc(P, Q, m=4):
    w = P.shape[0]; P, Q = P-P.mean(), Q-Q.mean(); F = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(P))*np.fft.fft2(Q)).real); c = w//2; x, y = h7._fit(F[c-m:c+m+1, c-m:c+m+1]); return x-m, y-m
def _field(G):
    k = lambda q: np.clip((q-12)/12., 0, 2); gx, gy = k(X), k(Y); i, j = np.minimum(gx.astype(int), 1), np.minimum(gy.astype(int), 1); a, b = gx-i, gy-j; return G[j, i]*(1-a)*(1-b)+G[j, i+1]*a*(1-b)+G[j+1, i]*(1-a)*b+G[j+1, i+1]*a*b
def estimate(A, B):
    u, v = h7.estimate(A, B); U, V = np.full((3, 3), u, float), np.full((3, 3), v, float)
    for it in range(4):
        fu, fv = _field(U), _field(V); a = map_coordinates(A, [Y-fv/2, X-fu/2], order=3, mode="nearest"); b = map_coordinates(B, [Y+fv/2, X+fu/2], order=3, mode="nearest")
        for j, cy in enumerate(C):
            for i, cx in enumerate(C): s = (slice(cy-12, cy+12), slice(cx-12, cx+12)); du, dv = _cc(a[s], b[s]); U[j, i] += np.clip(du, -2, 2); V[j, i] += np.clip(dv, -2, 2)
        md = lambda G: np.where(np.abs(G-np.median(G)) > 4, np.median(G), G); U, V = md(U), md(V)
    return U[1, 1], V[1, 1]
