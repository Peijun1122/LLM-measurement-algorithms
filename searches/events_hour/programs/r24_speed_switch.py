import numpy as np
from scipy.ndimage import gaussian_filter
# Slow patches (under 30 px/s after the coarse stages) keep the wide Gaussian window for the fine search, where noise outweighs mixing with the surroundings; faster ones switch to the super-Gaussian. Coarse search with Gaussian 17, finer search stages and Newton with super-Gaussian R 18 (can still move to the centre's basin). Search window 17. Newton refinement with super-Gaussian window exp(-(r/18)^4) (low leak), search with Gaussian 15.5 (low split). Search with window 15.5 px, then Newton refinement with a narrower 11 px window (less mixing of surroundings). r05 with window sigma 15.5 px. Thinning by a hash of the event time (unchanged by motion, unlike a stride). Final Newton refinement to convergence. Centre-windowed contrast maximisation (polarity channels, Gaussian window in the warped frame), started from the weak-form transport estimate, pattern search coarse to fine with parabolic finish.
# Weak form of the transport equation d_t rho + w.grad rho = 0, tested against space-time bumps that vanish on the patch border (estimated from the data) and at the window ends, so edges entering or leaving drop out; closed-form least squares, no search.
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
def _wf(x, y, t, p):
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
_G = 80; _H = _G // 2
def _J(x, y, t, pol, u, v, sig, sw):
    X = x - u * t; Y = y - v * t
    r2 = (X * X + Y * Y) / (sw * sw)
    a = np.exp(-0.5 * r2) if sw > 0 else np.exp(-r2 * r2)
    gx = X + _H; gy = Y + _H; i = np.floor(gx); j = np.floor(gy); fx = gx - i; fy = gy - j
    ok = (i >= 0) & (j >= 0) & (i < _G - 1) & (j < _G - 1)
    k = (pol * _G * _G + j * _G + i)[ok].astype(np.int64); fx = fx[ok]; fy = fy[ok]; a = a[ok]; N = 2 * _G * _G
    I = (np.bincount(k, a * (1 - fx) * (1 - fy), N) + np.bincount(k + 1, a * fx * (1 - fy), N)
         + np.bincount(k + _G, a * (1 - fx) * fy, N) + np.bincount(k + _G + 1, a * fx * fy, N)).reshape(2, _G, _G)
    S = gaussian_filter(I, (0, sig, sig), mode='constant', truncate=3.0)
    s = a.sum() + 1e-12
    return float((S * S).sum()) / (s * s)
def estimate(x, y, t, p):
    if t.size < 16: return 0.0, 0.0
    T = 0.05
    pol = (p > 0).astype(np.int64)
    if t.size > 5500:
        h = np.mod(np.round(t * 1e7) * 0.6180339887498949 + pol * 0.37, 1.0); k = h < 5500.0 / t.size
        x, y, t, pol = x[k], y[k], t[k], pol[k]
    tw = t / T  # velocities in px per window
    sw = 17.0
    try: u0, v0 = _wf(x, y, t, np.where(pol > 0, 1.0, -1.0)); u0 *= T; v0 *= T
    except Exception: u0, v0 = 0.0, 0.0
    if not (np.isfinite(u0) and np.isfinite(v0)) or np.hypot(u0, v0) > 40: u0, v0 = 0.0, 0.0
    cands = [(u0, v0), (0.0, 0.0)]
    sig = 2.5
    best = max((_J(x, y, tw, pol, cu, cv, sig, sw), cu, cv) for cu, cv in cands)
    for step, sig, sw in ((3.0, 2.5, 17.0), (1.5, 1.8, 17.0), (1.5, 1.8, -18.0), (0.75, 1.3, -18.0), (0.35, 1.0, -18.0), (0.15, 1.0, -18.0)):
        if sw < 0 and np.hypot(best[1], best[2]) < 1.5: sw = 17.0
        best = (_J(x, y, tw, pol, best[1], best[2], sig, sw), best[1], best[2])
        for _ in range(6):
            b0 = best
            for du, dv in ((step, 0), (-step, 0), (0, step), (0, -step), (step, step), (-step, -step), (step, -step), (-step, step)):
                c = (_J(x, y, tw, pol, b0[1] + du, b0[2] + dv, sig, sw), b0[1] + du, b0[2] + dv)
                if c[0] > best[0]: best = c
            if best is b0: break
    u, v = best[1], best[2]; h = 0.12; sw = -18.0
    for it in range(4):
        f0 = _J(x, y, tw, pol, u, v, 1.0, sw)
        fxp = _J(x, y, tw, pol, u + h, v, 1.0, sw); fxm = _J(x, y, tw, pol, u - h, v, 1.0, sw)
        fyp = _J(x, y, tw, pol, u, v + h, 1.0, sw); fym = _J(x, y, tw, pol, u, v - h, 1.0, sw)
        fpp = _J(x, y, tw, pol, u + h, v + h, 1.0, sw); fmm = _J(x, y, tw, pol, u - h, v - h, 1.0, sw)
        gxx = (fxp - 2 * f0 + fxm) / h ** 2; gyy = (fyp - 2 * f0 + fym) / h ** 2
        gxy = ((fpp - fxp - fyp + f0) + (fmm - fxm - fym + f0)) / (2 * h * h)
        g = np.array([(fxp - fxm) / (2 * h), (fyp - fym) / (2 * h)]); Hm = np.array([[gxx, gxy], [gxy, gyy]])
        lam, Q = np.linalg.eigh(Hm); lam = -np.maximum(np.abs(lam), 1e-9 * np.abs(lam).max() + 1e-30)
        d = -(Q @ ((Q.T @ g) / lam)); n = np.hypot(*d)
        if n > 0.3: d *= 0.3 / n
        u += d[0]; v += d[1]
        if n < 0.005: break
    return float(u / T), float(v / T)
