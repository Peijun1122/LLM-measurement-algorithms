import numpy as np
# Neighbouring pixels at different times: per-pixel mean event time on the pilot-warped grid (compact pixels only), 3x3 local plane fits give slowness vectors g with g.w = 1, solved in closed form and re-warped.
_SH = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
def estimate(x, y, t, p):
    tc = t - t.mean(); d = tc @ tc + 1e-18; u, v = (tc @ x) / d, (tc @ y) / d
    if t.size < 16: return float(u), float(v)
    Tm = np.abs(t).max() + 1e-9; Gs, off = 160, 80; size = 2 * Gs * Gs; pol = (p > 0).astype(np.int64); vmax = (0.25 * Tm) ** 2
    for _ in range(5):
        X = x - u * t; Y = y - v * t
        ix = np.floor(X + 0.5).astype(np.int64) + off; iy = np.floor(Y + 0.5).astype(np.int64) + off; ok = (ix >= 1) & (ix < Gs - 1) & (iy >= 1) & (iy < Gs - 1)
        idx = ((pol * Gs + ix) * Gs + iy)[ok]; tt = t[ok]; c = np.bincount(idx, minlength=size).astype(float); s1 = np.bincount(idx, tt, size); s2 = np.bincount(idx, tt * tt, size)
        cm = np.maximum(c, 1.0); T = s1 / cm; var = s2 / cm - T * T; good = ((c >= 2) & (var < vmax)).reshape(2, Gs, Gs); T = T.reshape(2, Gs, Gs)
        Tc = T[:, 1:-1, 1:-1]; gc = good[:, 1:-1, 1:-1]
        Sxx = np.zeros_like(Tc); Sxy = np.zeros_like(Tc); Syy = np.zeros_like(Tc); Sxt = np.zeros_like(Tc); Syt = np.zeros_like(Tc); Nn = np.zeros_like(Tc)
        for dx, dy in _SH:
            sl = (slice(None), slice(1 + dx, Gs - 1 + dx), slice(1 + dy, Gs - 1 + dy)); m = (good[sl] & gc).astype(float); dT = (T[sl] - Tc) * m
            Sxx += m * dx * dx; Sxy += m * dx * dy; Syy += m * dy * dy; Sxt += dT * dx; Syt += dT * dy; Nn += m
        det = Sxx * Syy - Sxy * Sxy; sel = gc & (Nn >= 3) & (det > 0.5)
        if sel.sum() < 5: break
        dt_ = det[sel]; gx = (Syy[sel] * Sxt[sel] - Sxy[sel] * Syt[sel]) / dt_; gy = (Sxx[sel] * Syt[sel] - Sxy[sel] * Sxt[sel]) / dt_; W = Nn[sel]
        A = np.array([[np.sum(W * gx * gx), np.sum(W * gx * gy)], [np.sum(W * gx * gy), np.sum(W * gy * gy)]]); r = np.array([np.sum(W * gx), np.sum(W * gy)])
        A = A + (1e-6 * np.trace(A) + 1e-30) * np.eye(2); s = np.linalg.solve(A, r); nrm = np.hypot(s[0], s[1]); s = s * min(1.0, 1000.0 / (nrm + 1e-12)); u += s[0]; v += s[1]
        if nrm < 0.5: break
    return float(u), float(v)
