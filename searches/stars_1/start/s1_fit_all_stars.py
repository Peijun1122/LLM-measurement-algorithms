"""Robust local deblending v2 (neighbours kept at least EXC px from the central star, detection noise includes profile-mismatch term): central star (soft position prior) plus neighbours detected with a PSF matched filter in the image and then in the residual; fluxes, positions (bounded moves) and a plane background fitted together in a 17x17 window with pixel weights that allow for profile mismatch of bright stars; close neighbours that collapse onto the central star are merged into it."""
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, correlate, maximum_filter
N = 48; C0 = 24.0; RW = 8; RD = 12; THR = 5.0; MERGE = 1.0; EXC = 1.3; ALPHA = 0.05; PRIOR = 0.5
K = 16; _T = {}
def _tab(P):
    k = P.tobytes()
    if k not in _T:
        if len(_T) > 4: _T.clear()
        C = spline_filter(np.pad(P, 3), order=3); n = P.shape[0] + 6
        g = np.arange(0, (n - 1) * K + 1) / K; GY, GX = np.meshgrid(g, g, indexing="ij")
        T = map_coordinates(C, [GY, GX], order=3, prefilter=False, mode="constant"); Ty, Tx = np.gradient(T, 1.0 / K)
        _T[k] = (T, Tx, Ty, P.shape[0] // 2 + 3, np.sqrt((P ** 2).sum()))
    return _T[k]
def _render(tab, xs, ys, PX, PY, deriv=False):
    T, Tx, Ty, c, _ = tab; L = T.shape[0] - 1
    u = (PY[:, None] - ys[None, :] + c) * K; v = (PX[:, None] - xs[None, :] + c) * K
    ok = (u >= 0) & (u < L) & (v >= 0) & (v < L); u = np.clip(u, 0, L - 1e-6); v = np.clip(v, 0, L - 1e-6)
    i = u.astype(int); j = v.astype(int); a = u - i; b = v - j
    lk = lambda A: ((A[i, j] * (1 - b) + A[i, j + 1] * b) * (1 - a) + (A[i + 1, j] * (1 - b) + A[i + 1, j + 1] * b) * a) * ok
    return (lk(T), -lk(Tx), -lk(Ty)) if deriv else lk(T)
Yg, Xg = np.mgrid[0:N, 0:N].astype(float)
WIN = (np.abs(Xg - C0) <= RW) & (np.abs(Yg - C0) <= RW); DET = (np.abs(Xg - C0) <= RD) & (np.abs(Yg - C0) <= RD)
PX, PY = Xg[WIN], Yg[WIN]; BW = np.c_[np.ones(PX.size), PX - C0, PY - C0]
def _fit(tab, d, xs, ys, x0, y0, sd, its):
    n = len(xs); inside = (np.abs(xs - C0) <= RW + 0.5) & (np.abs(ys - C0) <= RW + 0.5)
    w = np.ones(d.size) / sd
    for it in range(its + 1):
        M, Mx, My = _render(tab, xs, ys, PX, PY, True)
        A = np.c_[M, BW]; sol = np.linalg.lstsq(A * w[:, None], d * w, rcond=None)[0]; f = sol[:n]
        model = M @ np.maximum(f, 0)
        w = 1.0 / np.sqrt(sd ** 2 + (ALPHA * model) ** 2)
        if it == its: break
        r = d - A @ sol
        mv = inside & (f > 0); idx = np.nonzero(mv)[0]
        if len(idx) == 0: break
        J = np.c_[A, Mx[:, idx] * f[idx], My[:, idx] * f[idx]] * w[:, None]
        nb = A.shape[1]; k2 = len(idx)
        reg = np.zeros(nb + 2 * k2); tgt = np.zeros(nb + 2 * k2); reg[nb:] = 1.0
        if mv[0]:
            pw = 1.0 / PRIOR; reg[nb] = reg[nb + k2] = 1.0 + pw
            tgt[nb] = -(xs[0] - C0) * pw; tgt[nb + k2] = -(ys[0] - C0) * pw
        st = np.linalg.lstsq(np.r_[J, np.diag(reg)], np.r_[r * w, tgt], rcond=None)[0]
        dx = np.clip(st[nb:nb + k2], -.4, .4); dy = np.clip(st[nb + k2:], -.4, .4)
        xs = xs.copy(); ys = ys.copy(); xs[idx] += dx; ys[idx] += dy
        xs = np.clip(xs, x0 - 1.5, x0 + 1.5); ys = np.clip(ys, y0 - 1.5, y0 + 1.5)
        xs[0] = np.clip(xs[0], C0 - 1.0, C0 + 1.0); ys[0] = np.clip(ys[0], C0 - 1.0, C0 + 1.0)
        ddx = xs[1:] - xs[0]; ddy = ys[1:] - ys[0]; dd = np.hypot(ddx, ddy) + 1e-9; sc = np.maximum(1.0, EXC / dd)
        xs[1:] = xs[0] + ddx * sc; ys[1:] = ys[0] + ddy * sc
    return xs, ys, sol, w
def _peaks(img, tab, sd, xs, ys, noise=None):
    pn = tab[4]; mf = correlate(img, tab_P(tab), mode="constant")
    snr = mf / (sd * pn) if noise is None else mf / (pn * np.sqrt(sd ** 2 + correlate(noise ** 2, tab_P(tab) ** 2, mode="constant") / pn ** 2))
    pk = (snr == maximum_filter(snr, 3)) & (snr > THR) & DET
    j, i = np.nonzero(pk); o = np.argsort(-snr[j, i]); out = []
    for q in o:
        a, b = float(i[q]), float(j[q])
        if np.hypot(xs[0] - a, ys[0] - b) > EXC and np.all(np.hypot(xs - a, ys - b) > 1.5) and all(np.hypot(a - c, b - e) > 1.5 for c, e in out): out.append((a, b))
    return out
_PP = {}
def tab_P(tab): return _PP[id(tab)]
def estimate(S, P, sd):
    tab = _tab(P); _PP[id(tab)] = P
    S = S.astype(float); d = S[WIN]
    xs, ys = np.array([C0]), np.array([C0])
    img = S - np.median(S[DET])
    new = _peaks(img, tab, sd, xs, ys)
    for rnd in range(3):
        if new:
            xs = np.r_[xs, [a for a, b in new]]; ys = np.r_[ys, [b for a, b in new]]
        x0, y0 = xs.copy(), ys.copy()
        xs, ys, sol, w = _fit(tab, d, xs, ys, x0, y0, sd, 5)
        n = len(xs); f = sol[:n]
        # drop insignificant/negative neighbours and those merged into the central star
        dc = np.hypot(xs - xs[0], ys - ys[0])
        keep = (f > THR * 0.5 * sd / tab[4]); keep[0] = True
        xs, ys = xs[keep], ys[keep]
        if rnd == 2: break
        xs, ys, sol, w = _fit(tab, d, xs, ys, xs.copy(), ys.copy(), sd, 0)
        n = len(xs); f = sol[:n]
        Q = DET; QX, QY = Xg[Q], Yg[Q]
        res = np.zeros((N, N)); res[Q] = S[Q] - _render(tab, xs, ys, QX, QY) @ f - np.c_[np.ones(QX.size), QX - C0, QY - C0] @ sol[n:]
        mod = np.zeros((N, N)); mod[Q] = ALPHA * (_render(tab, xs, ys, QX, QY) @ np.maximum(f, 0))
        new = _peaks(res, tab, sd, xs, ys, mod)
        if not new: break
    xs, ys, sol, w = _fit(tab, d, xs, ys, xs.copy(), ys.copy(), sd, 0)
    return float(sol[0])
