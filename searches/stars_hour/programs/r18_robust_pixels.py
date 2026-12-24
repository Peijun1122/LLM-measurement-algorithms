"""s4 (clean visible neighbours, then a profile filter whose covariance holds white noise + clutter of unresolved stars), plus a third covariance term: the star itself differs from P (sub-pixel shift ~0.1 px, width ~3 %), a term that grows with the square of its light. Bright stars thus get flatter, shape-robust weights. The pixel noise term is not white: correlation exp(-d^2/(4*0.27)) as measured on the stamps (lag-1 ~0.4). In the neighbour fit, pixels are weighted by 1/sqrt(sd^2 + (5% model)^2) so the shape residual of a bright central star does not drive the neighbour fluxes; detection is unchanged. Shape mismatch allowance reduced (0.06 px, 2 %). Robust step: pixels of the box whose residual from the filter model exceeds 4 sigma of the covariance (unmodelled compact neighbours, defects) get their variance inflated and the filter is recomputed."""
ALPHA = 0.05
NS2 = 0.27
SSH = 0.06; SWD = 0.02
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, correlate, maximum_filter
from scipy.signal import correlate2d
N = 48; C0 = 24.0; RW = 7; RD = 10; DMIN = 1.9; THR = 4.0; KS = 16; ROUNDS = 3
H = 5; CG = np.exp(np.linspace(np.log(0.3), np.log(1000), 25)); JREF = 12; JSTAT = 6; CA = 0.6; CB = 1.5
Yg, Xg = np.mgrid[0:N, 0:N].astype(float)
WIN = (np.abs(Xg - C0) <= RW) & (np.abs(Yg - C0) <= RW); DET = (np.abs(Xg - C0) <= RD) & (np.abs(Yg - C0) <= RD)
PX, PY = Xg[WIN], Yg[WIN]; QX, QY = Xg[DET], Yg[DET]; FX, FY = Xg.ravel(), Yg.ravel()
RR = np.hypot(Xg - C0, Yg - C0); RING = (RR > 4) & (np.abs(Xg - C0) <= 19) & (np.abs(Yg - C0) <= 19)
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
        m = 2 * H + 1; A = correlate2d(P, P, mode="full"); c = A.shape[0] // 2
        Y, X = np.mgrid[-H:H + 1, -H:H + 1]; dy = Y.ravel()[:, None] - Y.ravel()[None]; dx = X.ravel()[:, None] - X.ravel()[None]
        K = A[c + dy, c + dx] / A[c, c]; B = np.c_[P[12 - H:13 + H, 12 - H:13 + H].ravel(), np.ones(m * m)]
        lam, U = np.linalg.eigh(K); UB = U.T @ B; Ws = []
        for cl in CG:
            CiB = U @ (UB / (1.0 + cl * lam)[:, None]); Ws.append((CiB @ np.linalg.inv(B.T @ CiB))[:, 0])
        Ws = np.array(Ws)
        one = np.array([C0])
        bw = np.c_[_render(tab, one, one, PX, PY), np.ones(PX.size), PX - C0, PY - C0]
        bq = np.c_[_render(tab, one, one, QX, QY), np.ones(QX.size), QX - C0, QY - C0]
        PP = np.zeros((N, N)); PP[12:37, 12:37] = P
        gy, gx = np.gradient(P); YY, XX = np.mgrid[-12:13, -12:13]; pw = -(2 * P + XX * gx + YY * gy)
        cr = lambda a: a[12 - H:13 + H, 12 - H:13 + H].ravel()
        G = np.c_[SSH * cr(gx), SSH * cr(gy), SWD * cr(pw)]
        _c[k] = (tab, np.sqrt((P ** 2).sum()), bw, bq, Ws, PP, K, B, G @ G.T, np.exp(-(dx ** 2 + dy ** 2) / (4 * NS2)))
    return _c[k]
def _fit(tab, base, d, xs, ys, its, wt=None):
    wt = np.ones(d.size) if wt is None else wt; n = len(xs); x0, y0 = xs.copy(), ys.copy(); nb = base.shape[1]
    for it in range(its + 1):
        if n:
            M, Mx, My = _render(tab, xs, ys, PX, PY, True); A = np.c_[base, M]
        else:
            A = base
        sol = np.linalg.lstsq(A * wt[:, None], d * wt, rcond=None)[0]
        if it == its or n == 0: break
        f = sol[nb:]; r = d - A @ sol
        idx = np.nonzero((f > 0) & (np.abs(xs - C0) <= RW) & (np.abs(ys - C0) <= RW))[0]
        if len(idx) == 0: break
        J = np.c_[A, Mx[:, idx] * f[idx], My[:, idx] * f[idx]] * wt[:, None]; r = r * wt; k2 = len(idx)
        lam = np.r_[np.zeros(A.shape[1]), np.full(2 * k2, 1e-3 * np.abs(J).max())]
        st = np.linalg.lstsq(np.r_[J, np.diag(lam)], np.r_[r, np.zeros(A.shape[1] + 2 * k2)], rcond=None)[0]
        na = A.shape[1]; xs = xs.copy(); ys = ys.copy()
        xs[idx] += np.clip(st[na:na + k2], -.4, .4); ys[idx] += np.clip(st[na + k2:], -.4, .4)
        xs = np.clip(xs, x0 - 1, x0 + 1); ys = np.clip(ys, y0 - 1, y0 + 1)
        dd = np.hypot(xs - C0, ys - C0) + 1e-9; sc = np.maximum(1, DMIN / dd); xs = C0 + (xs - C0) * sc; ys = C0 + (ys - C0) * sc
    return xs, ys, sol
def _peaks(res, P, pn, sd, xs, ys):
    snr = correlate(res, P, mode="constant") / (sd * pn)
    pk = (snr == maximum_filter(snr, 3)) & (snr > THR) & DET & (RR >= DMIN)
    j, i = np.nonzero(pk); o = np.argsort(-snr[j, i]); out = []
    for q in o:
        a, b = float(i[q]), float(j[q])
        if (len(xs) == 0 or np.all(np.hypot(xs - a, ys - b) > 1.5)) and all(np.hypot(a - c, b - e) > 1.5 for c, e in out): out.append((a, b))
    return out
def _clean(S, P, sd, tab, pn, bw, bq):
    d = S[WIN]; xs = np.zeros(0); ys = np.zeros(0); nb = bw.shape[1]; wt = None
    for rnd in range(ROUNDS + 1):
        xs, ys, sol = _fit(tab, bw, d, xs, ys, 4 if len(xs) else 0, wt)
        if len(xs):
            keep = sol[nb:] > 0.5 * THR * sd / pn
            if not keep.all():
                xs, ys = xs[keep], ys[keep]; xs, ys, sol = _fit(tab, bw, d, xs, ys, 0, wt)
        mw = bw[:, 0] * max(sol[0], 0) + (_render(tab, xs, ys, PX, PY) @ np.maximum(sol[nb:], 0) if len(xs) else 0)
        wt = sd / np.sqrt(sd ** 2 + (ALPHA * mw) ** 2)
        if rnd == ROUNDS: break
        res = np.zeros((N, N)); res[DET] = S[DET] - bq @ sol[:nb] - (_render(tab, xs, ys, QX, QY) @ sol[nb:] if len(xs) else 0)
        new = _peaks(res, P, pn, sd, xs, ys)
        if not new: break
        xs = np.r_[xs, [a for a, b in new]]; ys = np.r_[ys, [b for a, b in new]]
    if len(xs) == 0: return S
    return S - (_render(tab, xs, ys, FX, FY) @ sol[nb:]).reshape(N, N)
def _w(K, B, SG, cl, a, RN, box=None, out=None):
    C = RN + cl * K + a * SG
    if out is not None: C = C + np.diag(out * 1e6)
    CiB = np.linalg.solve(C, B); W = CiB @ np.linalg.inv(B.T @ CiB)
    if box is None: return W[:, 0]
    r = box - B @ (W.T @ box); s = np.sqrt(np.diag(C) * 1.0); return W[:, 0], r, C
def estimate(S, P, sd):
    tab, pn, bw, bq, Ws, PP, K, B, SG, RN = _prep(P); S = np.asarray(S, float)
    Cl = _clean(S, P, sd, tab, pn, bw, bq)
    box = Cl[24 - H:25 + H, 24 - H:25 + H].ravel()
    Rs = Cl - (box @ Ws[JREF]) * PP
    w = Ws[JSTAT].reshape(2 * H + 1, 2 * H + 1); o = correlate(Rs, w, mode="nearest")[RING]
    t = 1.4826 * np.median(np.abs(o - np.median(o))) / (sd * np.sqrt((w ** 2).sum()))
    c = float(np.clip(CA * t ** CB, CG[0], CG[-1]))
    f = box @ _w(K, B, SG, c, 0.0, RN)
    for it in range(2): f = box @ _w(K, B, SG, c, (max(f, 0) / sd) ** 2, RN)
    a = (max(f, 0) / sd) ** 2; w0, r, C = _w(K, B, SG, c, a, RN, box)
    # standardised residual: GLS residual whitened per pixel by its own conditional spread
    Ci = np.linalg.inv(C); z = (Ci @ r) / np.sqrt(np.diag(Ci)) / sd
    out = (np.abs(z) > 4).astype(float)
    if out.any(): f = box @ _w(K, B, SG, c, a, RN, None, out)
    return float(f)
