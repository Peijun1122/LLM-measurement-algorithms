"""Scene fit with a flexible central star. All stars in a 23x23 window are fitted with the profile P at free sub-pixel positions plus a plane background;
neighbours are found iteratively with a matched filter in the residual (noise includes a model-mismatch term so the wings of bright stars do not create
false neighbours). The central star additionally carries the three second derivatives of P (flux-free shape changes: broadening, ellipticity), held to a few
percent by a prior proportional to its flux, so that a real star that is wider or narrower than the average profile still gets its full light."""
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, correlate, maximum_filter
N = 48; C0 = 24.0; RW = 11; RD = 13; THR = 4.5; ALPHA = 0.04; KAPPA = 1e-4; EXC = 2.0; SEP = 1.5; CPOS = 0.0
Yg, Xg = np.mgrid[0:N, 0:N].astype(float)
WIN = (np.abs(Xg - C0) <= RW) & (np.abs(Yg - C0) <= RW); DET = (np.abs(Xg - C0) <= RD) & (np.abs(Yg - C0) <= RD)
PX, PY = Xg[WIN], Yg[WIN]; BASE = np.c_[np.ones(PX.size), (PX - C0) / RW, (PY - C0) / RW]
_c = {}
def _prep(P):
    k = P.tobytes()
    if k in _c: return _c[k]
    n = 64; Q = np.zeros((n, n)); Q[:25, :25] = P; Q = np.roll(Q, (-12, -12), (0, 1)); Fq = np.fft.fft2(Q); f = np.fft.fftfreq(n) * 2 * np.pi
    ky, kx = np.meshgrid(f, f, indexing="ij")
    def tab(m): T = np.real(np.fft.ifft2(Fq * m)); T = np.roll(T, (12 + 4, 12 + 4), (0, 1))[:33, :33]; return spline_filter(T, order=3)
    tabs = [tab(1), tab(1j * kx), tab(1j * ky), tab(-kx * kx), tab(-ky * ky), tab(-kx * ky)]   # P, dP/dx, dP/dy, Pxx, Pyy, Pxy (derivatives wrt pixel coords)
    _c.clear() if len(_c) > 4 else None; _c[k] = (tabs, np.sqrt((P ** 2).sum())); return _c[k]
def _r(T, x, y, X, Y): return map_coordinates(T, [Y - y + 16, X - x + 16], order=3, prefilter=False, mode="constant")
def _fit(tabs, d, sd, xs, ys, its, f_prev):
    n = len(xs)
    for it in range(its + 1):
        M = np.array([_r(tabs[0], xs[j], ys[j], PX, PY) for j in range(n)]).T
        D2 = np.array([_r(tabs[t], xs[0], ys[0], PX, PY) for t in (3, 4, 5)]).T
        A = np.c_[M, D2, BASE]; fp = np.maximum(f_prev, 1e-9)
        w = 1.0 / np.sqrt(sd ** 2 + (ALPHA * (M @ np.maximum(fp[:n], 0))) ** 2)
        lam = np.zeros(A.shape[1]); lam[n:n + 3] = 1.0 / (KAPPA * max(fp[0], 3 * sd))
        Aw = np.r_[A * w[:, None], np.diag(lam)]; dw = np.r_[d * w, np.zeros(A.shape[1])]
        sol = np.linalg.lstsq(Aw, dw, rcond=None)[0]; f = sol[:n]; f_prev = np.r_[np.maximum(f, 0), f_prev[n:]] if len(f_prev) > n else np.maximum(f, 0)
        if it == its: break
        r = d - A @ sol; idx = np.nonzero(f > 0)[0]
        if len(idx) == 0: break
        Jx = np.array([-_r(tabs[1], xs[j], ys[j], PX, PY) * f[j] for j in idx]).T; Jy = np.array([-_r(tabs[2], xs[j], ys[j], PX, PY) * f[j] for j in idx]).T
        J = np.c_[A, Jx, Jy] * w[:, None]; k2 = len(idx); reg = np.r_[lam, np.full(2 * k2, 1e-3 * np.abs(J).max())]
        st = np.linalg.lstsq(np.r_[J, np.diag(reg)], np.r_[r * w, np.zeros(J.shape[1])], rcond=None)[0]; na = A.shape[1]
        xs = xs.copy(); ys = ys.copy(); xs[idx] += np.clip(st[na:na + k2], -.3, .3); ys[idx] += np.clip(st[na + k2:], -.3, .3)
        xs[0] = np.clip(xs[0], C0 - CPOS, C0 + CPOS); ys[0] = np.clip(ys[0], C0 - CPOS, C0 + CPOS)
        dd = np.hypot(xs[1:] - xs[0], ys[1:] - ys[0]) + 1e-9; sc = np.maximum(1, EXC / dd); xs[1:] = xs[0] + (xs[1:] - xs[0]) * sc; ys[1:] = ys[0] + (ys[1:] - ys[0]) * sc
    return xs, ys, sol, f_prev
def estimate(S, P, sd):
    tabs, pn = _prep(P); S = np.asarray(S, float); d = S[WIN]
    xs = np.array([C0]); ys = np.array([C0]); fprev = np.array([max(S[23:26, 23:26].mean() - np.median(S), 0) / P.max()])
    QX, QY = Xg[DET], Yg[DET]
    for rnd in range(4):
        xs, ys, sol, fprev = _fit(tabs, d, sd, xs, ys, 3 if rnd else 2, fprev)
        n = len(xs); f = sol[:n]
        keep = f > 0.5 * THR * sd / pn; keep[0] = True
        if not keep.all(): xs, ys, fprev = xs[keep], ys[keep], fprev[keep]; xs, ys, sol, fprev = _fit(tabs, d, sd, xs, ys, 0, fprev); n = len(xs); f = sol[:n]
        if rnd == 3: break
        Mq = np.array([_r(tabs[0], xs[j], ys[j], QX, QY) for j in range(n)]).T
        Dq = np.array([_r(tabs[t], xs[0], ys[0], QX, QY) for t in (3, 4, 5)]).T
        mod = Mq @ f + Dq @ sol[n:n + 3] + np.c_[np.ones(QX.size), (QX - C0) / RW, (QY - C0) / RW] @ sol[n + 3:]
        res = np.zeros((N, N)); res[DET] = S[DET] - mod; mm = np.zeros((N, N)); mm[DET] = (ALPHA * (Mq @ np.maximum(f, 0))) ** 2
        snr = correlate(res, P, mode="constant") / (pn * np.sqrt(sd ** 2 + correlate(mm, P ** 2, mode="constant") / pn ** 2))
        pk = (snr == maximum_filter(snr, 3)) & (snr > THR) & DET
        jj, ii = np.nonzero(pk); o = np.argsort(-snr[jj, ii]); new = []
        for q in o:
            a, b = float(ii[q]), float(jj[q])
            if np.hypot(a - xs[0], b - ys[0]) > EXC and np.all(np.hypot(xs - a, ys - b) > SEP) and all(np.hypot(a - c, b - e) > SEP for c, e in new): new.append((a, b))
        if not new: break
        xs = np.r_[xs, [a for a, b in new]]; ys = np.r_[ys, [b for a, b in new]]; fprev = np.r_[fprev, [max(snr[int(b), int(a)] * sd / pn, 0) for a, b in new]]
    return float(sol[0])
