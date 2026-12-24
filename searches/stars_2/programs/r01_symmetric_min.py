"""Point-symmetry deblending: a star is symmetric about its centre, its neighbours are not. The stamp is replaced by the
pixel-wise minimum of itself and its 180-degree rotation about the centre (light that has no mirror partner is removed);
the same operation is applied to the profile; flux = least-squares amplitude of the symmetrised profile plus a constant
in the pixels within 4 px of the centre."""
import numpy as np
RFIT = 4.0
Yg, Xg = np.mgrid[0:49, 0:49].astype(float); M = np.hypot(Xg - 24, Yg - 24) <= RFIT
def estimate(S, P, sd):
    I = np.pad(np.asarray(S, float), ((0, 1), (0, 1)), mode='edge')
    PP = np.zeros((49, 49)); PP[12:37, 12:37] = P
    T = np.minimum(I, I[::-1, ::-1]); TP = np.minimum(PP, PP[::-1, ::-1])
    A = np.c_[TP[M], np.ones(M.sum())]
    return float(np.linalg.lstsq(A, T[M], rcond=None)[0][0])
