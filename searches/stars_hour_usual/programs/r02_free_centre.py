"""Neighbours are fitted and subtracted together with the central star, whose position is free (within 1 px); then the light is read
with a generalised least squares profile filter (white noise + clutter of unresolved stars) using the profile placed at the fitted position."""
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, correlate, maximum_filter
from scipy.signal import correlate2d
N = 48; C0 = 24.0; RW = 7; RD = 10; DMIN = 1.9; THR = 4.0; KS = 16; ROUNDS = 3; H = 5; JSTAT = 2.28; CA = 0.6; CB = 1.5
Yg, Xg = np.mgrid[0:N, 0:N].astype(float)
WIN = (np.abs(Xg - C0) <= RW) & (np.abs(Yg - C0) <= RW); DET = (np.abs(Xg - C0) <= RD) & (np.abs(Yg - C0) <= RD)
PX, PY = Xg[WIN], Yg[WIN]; QX, QY = Xg[DET], Yg[DET]; FX, FY = Xg.ravel(), Yg.ravel()
BOX = (np.abs(Xg - C0) <= H) & (np.abs(Yg - C0) <= H); BX, BY = Xg[BOX], Yg[BOX]
RR = np.hypot(Xg - C0, Yg - C0); RING = (RR > 4) & (np.abs(Xg - C0) <= 19) & (np.abs(Yg - C0) <= 19)
BW = np.c_[np.ones(PX.size), PX - C0, PY - C0]; BQ = np.c_[np.ones(QX.size), QX - C0, QY - C0]
_c = {}
def _render(tab, xs, ys, X, Y, deriv=False):
    T, Tx, Ty, c = tab; L = T.shape[0] - 1
    u = (Y[:, None] - ys[None, :] + c) * KS; v = (X[:, None] - xs[None, :] + c) * KS
    ok = (u >= 0) & (u < L) & (v >= 0) & (v < L); u = np.clip(u, 0, L - 1e-6); v = np.clip(v, 0, L - 1e-6)
    i = u.astype(int); j = v.astype(int); a = u - i; b = v - j
    lk = lambda A: ((A[i, j] * (1 - b) + A[i, j + 1] * b) * (1 - a) + (A[i + 1, j] * (1 - b) + A[i + 1, j + 1] * b) * a) * ok
    return (lk(T), -lk(Tx), -lk(Ty)) if deriv else lk(T)
def _prep(P):
    k = P.tobytes()
    if k not in _c:
        if len(_c) > 4: _c.clear()
        C = spline_filter(np.pad(P, 3), order=3); n = P.shape[0] + 6
        g = np.arange(0, (n - 1) * KS + 1) / KS; GY, GX = np.meshgrid(g, g, indexing="ij")
        T = map_coordinates(C, [GY, GX], order=3, prefilter=False, mode="constant"); Ty, Tx = np.gradient(T, 1.0 / KS)
        tab = (T, Tx, Ty, P.shape[0] // 2 + 3)
        A = correlate2d(P, P, mode="full"); c = A.shape[0] // 2
        dy = (BY[:, None] - BY[None]).astype(int); dx = (BX[:, None] - BX[None]).astype(int)
        K = A[c + dy, c + dx] / A[c, c]; lam, U = np.linalg.eigh(K)
        _c[k] = (tab, np.sqrt((P ** 2).sum()), lam, U)
    return _c[k]
def _gls(lam, U, B, cl):
    UB = U.T @ B; CiB = U @ (UB / (1.0 + cl * lam)[:, None]); return (CiB @ np.linalg.inv(B.T @ CiB))[:, 0]
def _fit(tab, d, xs, ys, its):
    n = len(xs); x0, y0 = xs.copy(), ys.copy(); nb = 3
    for it in range(its + 1):
        M, Mx, My = _render(tab, xs, ys, PX, PY, True); A = np.c_[BW, M]
        sol = np.linalg.lstsq(A, d, rcond=None)[0]
        if it == its: break
        f = sol[nb:]; r = d - A @ sol
        idx = np.nonzero((f > 0) & (np.abs(xs - C0) <= RW) & (np.abs(ys - C0) <= RW))[0]
        if len(idx) == 0: break
        J = np.c_[A, Mx[:, idx] * f[idx], My[:, idx] * f[idx]]; k2 = len(idx)
        lm = np.r_[np.zeros(A.shape[1]), np.full(2 * k2, 1e-3 * np.abs(J).max())]
        st = np.linalg.lstsq(np.r_[J, np.diag(lm)], np.r_[r, np.zeros(A.shape[1] + 2 * k2)], rcond=None)[0]
        na = A.shape[1]; xs = xs.copy(); ys = ys.copy()
        xs[idx] += np.clip(st[na:na + k2], -.4, .4); ys[idx] += np.clip(st[na + k2:], -.4, .4)
        xs = np.clip(xs, x0 - 1, x0 + 1); ys = np.clip(ys, y0 - 1, y0 + 1)
        xs[0] = np.clip(xs[0], C0 - 1, C0 + 1); ys[0] = np.clip(ys[0], C0 - 1, C0 + 1)
        ex, ey = xs[1:] - xs[0], ys[1:] - ys[0]; dd = np.hypot(ex, ey) + 1e-9; sc = np.maximum(1, DMIN / dd)
        xs[1:] = xs[0] + ex * sc; ys[1:] = ys[0] + ey * sc
    return xs, ys, sol
def _peaks(res, P, pn, sd, xs, ys):
    snr = correlate(res, P, mode="constant") / (sd * pn)
    pk = (snr == maximum_filter(snr, 3)) & (snr > THR) & DET & (np.hypot(Xg - xs[0], Yg - ys[0]) >= DMIN)
    j, i = np.nonzero(pk); o = np.argsort(-snr[j, i]); out = []
    for q in o:
        a, b = float(i[q]), float(j[q])
        if np.all(np.hypot(xs - a, ys - b) > 1.5) and all(np.hypot(a - c, b - e) > 1.5 for c, e in out): out.append((a, b))
    return out
def _clean(S, P, sd, tab, pn):
    d = S[WIN]; xs = np.array([C0]); ys = np.array([C0])
    for rnd in range(ROUNDS + 1):
        xs, ys, sol = _fit(tab, d, xs, ys, 4)
        keep = sol[3:] > 0.5 * THR * sd / pn; keep[0] = True
        if not keep.all(): xs, ys = xs[keep], ys[keep]; xs, ys, sol = _fit(tab, d, xs, ys, 0)
        if rnd == ROUNDS: break
        res = np.zeros((N, N)); res[DET] = S[DET] - BQ @ sol[:3] - _render(tab, xs, ys, QX, QY) @ sol[3:]
        new = _peaks(res, P, pn, sd, xs, ys)
        if not new: break
        xs = np.r_[xs, [a for a, b in new]]; ys = np.r_[ys, [b for a, b in new]]
    Cl = S - (_render(tab, xs[1:], ys[1:], FX, FY) @ sol[4:]).reshape(N, N) if len(xs) > 1 else S
    return Cl, xs[0], ys[0], sol[3]
def estimate(S, P, sd):
    tab, pn, lam, U = _prep(P); S = np.asarray(S, float)
    Cl, xc, yc, f0 = _clean(S, P, sd, tab, pn)
    o1 = np.array([xc]); o2 = np.array([yc])
    B = np.c_[_render(tab, o1, o2, BX, BY)[:, 0], np.ones(BX.size)]
    box = Cl[BOX]
    Rs = Cl - f0 * _render(tab, o1, o2, FX, FY)[:, 0].reshape(N, N)
    w = np.zeros((N, N)); w[BOX] = _gls(lam, U, B, JSTAT); w = w[24 - H:25 + H, 24 - H:25 + H]
    o = correlate(Rs, w, mode="nearest")[RING]
    t = 1.4826 * np.median(np.abs(o - np.median(o))) / (sd * np.sqrt((w ** 2).sum()))
    c = np.clip(CA * t ** CB, 0.3, 1000)
    return float(box @ _gls(lam, U, B, c))
