"""Two stages. (1) Resolved neighbours (matched-filter peaks at least DMIN px from the centre, found in the image and once more in the residual) are fitted together with the central star (profile and its two position derivatives at the stamp centre) and a plane background in a 19x19 window, then subtracted. (2) The central star's light is read from the cleaned image with a fixed whitened profile filter (profile + constant, white noise plus unresolved-star clutter covariance) in a 9x9 box."""
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, correlate, maximum_filter
from scipy.signal import correlate2d
N = 48; C0 = 24.0; H = 4; CLUT = 10.0; RW = 9; RD = 12; DMIN = 2.5; THR = 5.0; ALPHA = 0.05; K = 16
Yg, Xg = np.mgrid[0:N, 0:N].astype(float)
WIN = (np.abs(Xg - C0) <= RW) & (np.abs(Yg - C0) <= RW); DET = (np.abs(Xg - C0) <= RD) & (np.abs(Yg - C0) <= RD)
PX, PY = Xg[WIN], Yg[WIN]; BW = np.c_[np.ones(PX.size), PX - C0, PY - C0]
_c = {}
def _prep(P):
    k = P.tobytes()
    if k not in _c:
        if len(_c) > 4: _c.clear()
        C = spline_filter(np.pad(P, 3), order=3); n = P.shape[0] + 6
        g = np.arange(0, (n - 1) * K + 1) / K; GY, GX = np.meshgrid(g, g, indexing="ij")
        T = map_coordinates(C, [GY, GX], order=3, prefilter=False, mode="constant"); Ty, Tx = np.gradient(T, 1.0 / K)
        tab = (T, Tx, Ty, P.shape[0] // 2 + 3)
        m = 2 * H + 1; A = correlate2d(P, P, mode="full"); c = A.shape[0] // 2
        Y, X = np.mgrid[-H:H + 1, -H:H + 1]; dy = Y.ravel()[:, None] - Y.ravel()[None]; dx = X.ravel()[:, None] - X.ravel()[None]
        Ci = np.linalg.inv(np.eye(m * m) + CLUT * A[c + dy, c + dx] / A[c, c])
        B = np.c_[P[12 - H:13 + H, 12 - H:13 + H].ravel(), np.ones(m * m)]
        w = (Ci @ B @ np.linalg.inv(B.T @ Ci @ B))[:, 0]
        _c[k] = (tab, w, np.sqrt((P ** 2).sum()))
    return _c[k]
def _render(tab, xs, ys, QX, QY, deriv=False):
    T, Tx, Ty, c = tab; L = T.shape[0] - 1
    u = (QY[:, None] - ys[None, :] + c) * K; v = (QX[:, None] - xs[None, :] + c) * K
    ok = (u >= 0) & (u < L) & (v >= 0) & (v < L); u = np.clip(u, 0, L - 1e-6); v = np.clip(v, 0, L - 1e-6)
    i = u.astype(int); j = v.astype(int); a = u - i; b = v - j
    lk = lambda A: ((A[i, j] * (1 - b) + A[i, j + 1] * b) * (1 - a) + (A[i + 1, j] * (1 - b) + A[i + 1, j + 1] * b) * a) * ok
    return (lk(T), -lk(Tx), -lk(Ty)) if deriv else lk(T)
def _peaks(img, P, pn, sd, xs, ys, noise=None):
    mf = correlate(img, P, mode="constant")
    den = sd * pn if noise is None else pn * np.sqrt(sd ** 2 + correlate(noise ** 2, P ** 2, mode="constant") / pn ** 2)
    snr = mf / den
    pk = (snr == maximum_filter(snr, 3)) & (snr > THR) & DET & (np.hypot(Xg - C0, Yg - C0) >= DMIN)
    j, i = np.nonzero(pk); o = np.argsort(-snr[j, i]); out = []
    for q in o:
        a, b = float(i[q]), float(j[q])
        if (len(xs) == 0 or np.all(np.hypot(xs - a, ys - b) > 1.5)) and all(np.hypot(a - c, b - e) > 1.5 for c, e in out): out.append((a, b))
    return out
def _fit(tab, d, xs, ys, sd, its):
    n = len(xs); x0, y0 = xs.copy(), ys.copy()
    Mc, Mcx, Mcy = _render(tab, np.array([C0]), np.array([C0]), PX, PY, True)
    base = np.c_[Mc, Mcx, Mcy, BW]; w = np.ones(d.size) / sd
    for it in range(its + 1):
        if n:
            M, Mx, My = _render(tab, xs, ys, PX, PY, True); A = np.c_[base, M]
        else:
            A = base
        sol = np.linalg.lstsq(A * w[:, None], d * w, rcond=None)[0]; f = sol[6:]
        model = Mc[:, 0] * max(sol[0], 0) + (M @ np.maximum(f, 0) if n else 0)
        w = 1.0 / np.sqrt(sd ** 2 + (ALPHA * model) ** 2)
        if it == its or n == 0: break
        r = d - A @ sol; inside = (np.abs(xs - C0) <= RW) & (np.abs(ys - C0) <= RW) & (f > 0); idx = np.nonzero(inside)[0]
        if len(idx) == 0: break
        J = np.c_[A, Mx[:, idx] * f[idx], My[:, idx] * f[idx]] * w[:, None]; nb = A.shape[1]; k2 = len(idx)
        st = np.linalg.lstsq(np.r_[J, np.diag(np.r_[np.zeros(nb), np.ones(2 * k2)])], np.r_[r * w, np.zeros(nb + 2 * k2)], rcond=None)[0]
        xs = xs.copy(); ys = ys.copy(); xs[idx] += np.clip(st[nb:nb + k2], -.4, .4); ys[idx] += np.clip(st[nb + k2:], -.4, .4)
        xs = np.clip(xs, x0 - 1, x0 + 1); ys = np.clip(ys, y0 - 1, y0 + 1)
        dd = np.hypot(xs - C0, ys - C0) + 1e-9; sc = np.maximum(1, (DMIN - 0.5) / dd); xs = C0 + (xs - C0) * sc; ys = C0 + (ys - C0) * sc
    return xs, ys, sol
def estimate(S, P, sd):
    tab, wf, pn = _prep(P); S = np.asarray(S, float); d = S[WIN]
    xs = np.zeros(0); ys = np.zeros(0)
    new = _peaks(S - np.median(S[DET]), P, pn, sd, xs, ys)
    for rnd in range(2):
        if new: xs = np.r_[xs, [a for a, b in new]]; ys = np.r_[ys, [b for a, b in new]]
        xs, ys, sol = _fit(tab, d, xs, ys, sd, 3)
        f = sol[6:]; keep = f > 0.5 * THR * sd / pn; xs, ys = xs[keep], ys[keep]
        if rnd == 1: break
        xs, ys, sol = _fit(tab, d, xs, ys, sd, 0); f = sol[6:]
        QX, QY = Xg[DET], Yg[DET]
        cen = _render(tab, np.array([C0]), np.array([C0]), QX, QY)[:, 0] * sol[0]
        nbm = _render(tab, xs, ys, QX, QY) @ f if len(xs) else 0
        res = np.zeros((N, N)); res[DET] = S[DET] - cen - nbm - np.c_[np.ones(QX.size), QX - C0, QY - C0] @ sol[3:6]
        mod = np.zeros((N, N)); mod[DET] = ALPHA * (np.maximum(cen, 0) + (_render(tab, xs, ys, QX, QY) @ np.maximum(f, 0) if len(xs) else 0))
        new = _peaks(res, P, pn, sd, xs, ys, mod)
        if not new: break
    if len(xs):
        xs, ys, sol = _fit(tab, d, xs, ys, sd, 0); f = sol[6:]
        QX, QY = Xg[C0 - H:C0 + H + 1, C0 - H:C0 + H + 1].ravel() if False else None, None
        bx, by = np.mgrid[-H:H + 1, -H:H + 1]; QX = (by.ravel() + C0).astype(float); QY = (bx.ravel() + C0).astype(float)
        cl = S[int(C0) - H:int(C0) + H + 1, int(C0) - H:int(C0) + H + 1].ravel() - _render(tab, xs, ys, QX, QY) @ f
    else:
        cl = S[int(C0) - H:int(C0) + H + 1, int(C0) - H:int(C0) + H + 1].ravel()
    return float(cl @ wf)
