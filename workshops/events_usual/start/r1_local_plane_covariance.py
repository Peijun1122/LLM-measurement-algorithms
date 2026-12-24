import numpy as np
# Space-time covariance: in each 8x8 px cell and polarity, the smallest principal axis of the (x, y, t) event cloud is the local edge-plane normal n, giving the aperture constraint n_xy.w + S*n_t = 0; pooled closed-form least squares weighted by planarity.
def estimate(x, y, t, p):
    tc = t - t.mean(); d = tc @ tc + 1e-18; u, v = (tc @ x) / d, (tc @ y) / d
    if t.size < 16: return float(u), float(v)
    Tm = np.abs(t).max() + 1e-9; S = 8.0 / Tm; tau = t * S; pol = (p > 0).astype(np.int64); cs, G = 8.0, 14; half = G * cs / 2.0; nC = 2 * G * G
    for _ in range(3):
        X = x - u * t; Y = y - v * t
        ix = np.floor((X + half) / cs).astype(np.int64); iy = np.floor((Y + half) / cs).astype(np.int64); ok = (ix >= 0) & (ix < G) & (iy >= 0) & (iy < G)
        cell = ((ix * G + iy) * 2 + pol)[ok]; Xo = X[ok] - (ix[ok] + 0.5) * cs + half; Yo = Y[ok] - (iy[ok] + 0.5) * cs + half; To = tau[ok]
        n = np.bincount(cell, minlength=nC).astype(float); bs = lambda w: np.bincount(cell, w, nC)
        sx, sy, st = bs(Xo), bs(Yo), bs(To); sxx, sxy, sxt = bs(Xo * Xo), bs(Xo * Yo), bs(Xo * To); syy, syt, stt = bs(Yo * Yo), bs(Yo * To), bs(To * To)
        sel = n >= 8
        if sel.sum() < 2: break
        nn = n[sel]; mx, my, mt = sx[sel] / nn, sy[sel] / nn, st[sel] / nn; Cm = np.empty((nn.size, 3, 3))
        Cm[:, 0, 0] = sxx[sel] / nn - mx * mx; Cm[:, 1, 1] = syy[sel] / nn - my * my; Cm[:, 2, 2] = stt[sel] / nn - mt * mt
        Cm[:, 0, 1] = Cm[:, 1, 0] = sxy[sel] / nn - mx * my; Cm[:, 0, 2] = Cm[:, 2, 0] = sxt[sel] / nn - mx * mt; Cm[:, 1, 2] = Cm[:, 2, 1] = syt[sel] / nn - my * mt
        lam, vec = np.linalg.eigh(Cm); nv = vec[:, :, 0]; q = (lam[:, 1] - lam[:, 0]) / (lam[:, 1] + 1e-12); W = nn * q * q
        a = nv[:, :2]; c = nv[:, 2]; A = (W[:, None, None] * a[:, :, None] * a[:, None, :]).sum(0); r = -S * ((W * c) @ a)
        A = A + (1e-9 * np.trace(A) + 1e-30) * np.eye(2); s = np.linalg.solve(A, r); nrm = np.hypot(s[0], s[1]); s = s * min(1.0, 1500.0 / (nrm + 1e-12)); u += s[0]; v += s[1]
    return float(u), float(v)
