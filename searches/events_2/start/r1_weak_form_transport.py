import numpy as np
# Weak form of the transport equation d_t rho + w.grad rho = 0, tested against space-time bumps that vanish on the patch border (estimated from the data) and at the window ends, so edges entering or leaving drop out; closed-form least squares, no search.
def _env(s):
    inside = np.abs(s) < 1.0
    e = np.where(inside, 0.5 * (1.0 + np.cos(np.pi * s)), 0.0)
    de = np.where(inside, -0.5 * np.pi * np.sin(np.pi * s), 0.0)
    return e, de
def _basis(s, J=3):
    e, de = _env(s)
    F, D = [e], [de]
    for j in range(1, J + 1):
        w = j * np.pi
        c, sn = np.cos(w * s), np.sin(w * s)
        F.append(e * c); D.append(de * c - e * w * sn)
        F.append(e * sn); D.append(de * sn + e * w * c)
    return np.array(F), np.array(D)
def _frame(x, y, t, Tm, B=8):
    tc = t - t.mean(); d = tc @ tc + 1e-18
    b = np.clip(((t + Tm) / (2.0 * Tm) * B).astype(np.int64), 0, B - 1)
    cnt = np.bincount(b, minlength=B); tb = np.bincount(b, t, minlength=B) / np.maximum(cnt, 1); ok = cnt >= 3
    res = []
    for c in (x, y):
        w0 = (tc @ c) / d; z = c - w0 * t
        if ok.sum() < 3:
            res.append((w0, z.min(), z.max())); continue
        lo = np.full(B, np.inf); hi = np.full(B, -np.inf)
        np.minimum.at(lo, b, z); np.maximum.at(hi, b, z)
        tt, L, H = tb[ok], lo[ok], hi[ok]; ttc = tt - tt.mean(); dd = ttc @ ttc + 1e-18
        sL = (ttc @ L) / dd; sH = (ttc @ H) / dd
        rL = np.mean((L - L.mean() - sL * ttc) ** 2) + 1e-3; rH = np.mean((H - H.mean() - sH * ttc) ** 2) + 1e-3
        s = (sL / rL + sH / rH) / (1.0 / rL + 1.0 / rH)
        res.append((w0 + s, np.mean(L - s * tt), np.mean(H - s * tt)))
    return res
def estimate(x, y, t, p):
    if t.size < 16: return 0.0, 0.0
    Tm = np.abs(t).max() + 1e-9
    (uf, lx, hx), (vf, ly, hy) = _frame(x, y, t, Tm)
    cx, cy = 0.5 * (lx + hx), 0.5 * (ly + hy)
    rx = max(0.5 * (hx - lx), 4.0) + 0.5; ry = max(0.5 * (hy - ly), 4.0) + 0.5
    X = (x - uf * t - cx) / rx; Y = (y - vf * t - cy) / ry; tau = np.clip(t / Tm, -1.0, 1.0)
    Fx, Dx = _basis(X); Fy, Dy = _basis(Y); Dx = Dx / rx; Dy = Dy / ry
    Fx2, Fy2, Dx2, Dy2 = Fx * Fx, Fy * Fy, Dx * Dx, Dy * Dy
    om = 1.0 - tau * tau
    psis = ((om * om, -4.0 * tau * om / Tm), (tau * om * om, om * (1.0 - 5.0 * tau * tau) / Tm))
    AX, AY, BB, V0, V1 = [], [], [], [], []
    for m in (p > 0, p <= 0):
        mf = m.astype(float)
        for ps, dps in psis:
            a = ps * mf; da = dps * mf
            AX.append(((Dx * a) @ Fy.T).ravel()); AY.append(((Fx * a) @ Dy.T).ravel()); BB.append(-((Fx * da) @ Fy.T).ravel())
            V0.append(((Fx2 * (da * da)) @ Fy2.T).ravel()); V1.append(((Dx2 * (a * a)) @ Fy2.T + (Fx2 * (a * a)) @ Dy2.T).ravel())
    AX, AY, BB = np.concatenate(AX), np.concatenate(AY), np.concatenate(BB); V0, V1 = np.concatenate(V0), np.concatenate(V1)
    w = np.zeros(2); s2 = 150.0 ** 2
    for _ in range(2):
        wt = 1.0 / np.sqrt(V0 + s2 * V1 + 1e-30); A = np.stack([AX * wt, AY * wt], 1); M = A.T @ A
        M = M + (1e-9 * np.trace(M) + 1e-30) * np.eye(2); w = np.linalg.solve(M, A.T @ (BB * wt)); s2 = w @ w + 50.0 ** 2
    return float(uf + w[0]), float(vf + w[1])
