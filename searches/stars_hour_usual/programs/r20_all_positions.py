"""r18 where the simultaneous fit also refines the positions of all neighbours (a full simultaneous fit of the region). r17 plus a second detection pass on the residual of the simultaneous fit (stars missed by the cleaning are added, then refit). r15 where the final robust fit over r<=14 is simultaneous: central star (free position) + quadratic sky + fluxes of all detected neighbours (positions from the cleaning, detection out to 14 px). r11 with the position of the central star free (within 1 px) in the final joint fit. r10 with the joint fit over r<=14 px (longer lever arm for the sky curvature, less degeneracy with the profile): central profile + quadratic sky, Huber weights (instead of separate annulus sky and core fit). Cleaning as r09: r08 with quadratic background terms also in the neighbour cleaning fit. r07 with the sky as a robust quadratic surface fitted to the cleaned stamp at 5-14 px (gradients and curvature from the cluster glow and far bright wings), evaluated pixel by pixel in the core. r05 with a robust (Huber, c = 2 sigma) core fit, so pixels hit by unsubtracted neighbours in the core count less. Variant of r04 with the position of the central star held at the centre. Neighbours cleaned as in s4 (wider window); then classic crowded-field reading: local sky from a clipped annulus (6-11 px) of the cleaned stamp,
flux of the central star (position fixed at the centre) fitted inside the fitting radius (3 px) with the sky held fixed; sky and fit iterated."""
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, correlate, maximum_filter
from scipy.signal import correlate2d
N = 48; C0 = 24.0; RW = 9; RD = 14; DMIN = 1.9; THR = 4.0; KS = 16; ROUNDS = 4; RFIT = 3.0; HUB = 2.0; RJ = 14.0; R1 = 5.0; R2 = 14.0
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
        q = lambda X, Y: np.c_[np.ones(X.size), (X - C0) / 10, (Y - C0) / 10, ((X - C0) / 10) ** 2, (X - C0) * (Y - C0) / 100, ((Y - C0) / 10) ** 2]; bw = np.c_[_render(tab, one, one, PX, PY), q(PX, PY)]
        bq = np.c_[_render(tab, one, one, QX, QY), q(QX, QY)]
        PP = np.zeros((N, N)); PP[12:37, 12:37] = P
        _c[k] = (tab, np.sqrt((P ** 2).sum()), bw, bq, Ws, PP)
    return _c[k]
def _fit(tab, base, d, xs, ys, its):
    n = len(xs); x0, y0 = xs.copy(), ys.copy(); nb = base.shape[1]
    for it in range(its + 1):
        if n:
            M, Mx, My = _render(tab, xs, ys, PX, PY, True); A = np.c_[base, M]
        else:
            A = base
        sol = np.linalg.lstsq(A, d, rcond=None)[0]
        if it == its or n == 0: break
        f = sol[nb:]; r = d - A @ sol
        idx = np.nonzero((f > 0) & (np.abs(xs - C0) <= RW) & (np.abs(ys - C0) <= RW))[0]
        if len(idx) == 0: break
        J = np.c_[A, Mx[:, idx] * f[idx], My[:, idx] * f[idx]]; k2 = len(idx)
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
    d = S[WIN]; xs = np.zeros(0); ys = np.zeros(0); nb = bw.shape[1]
    for rnd in range(ROUNDS + 1):
        xs, ys, sol = _fit(tab, bw, d, xs, ys, 4 if len(xs) else 0)
        if len(xs):
            keep = sol[nb:] > 0.5 * THR * sd / pn
            if not keep.all():
                xs, ys = xs[keep], ys[keep]; xs, ys, sol = _fit(tab, bw, d, xs, ys, 0)
        if rnd == ROUNDS: break
        res = np.zeros((N, N)); res[DET] = S[DET] - bq @ sol[:nb] - (_render(tab, xs, ys, QX, QY) @ sol[nb:] if len(xs) else 0)
        new = _peaks(res, P, pn, sd, xs, ys)
        if not new: break
        xs = np.r_[xs, [a for a, b in new]]; ys = np.r_[ys, [b for a, b in new]]
    return xs, ys
def _surf(I, m, xc, yc):
    x = (Xg[m] - xc) / 10; y = (Yg[m] - yc) / 10; v = I[m]; A = np.c_[np.ones(v.size), x, y, x * x, x * y, y * y]; k = np.ones(v.size, bool)
    for _ in range(6):
        c = np.linalg.lstsq(A[k], v[k], rcond=None)[0]; r = v - A @ c; s = 1.4826 * np.median(np.abs(r[k])) + 1e-9; k2 = np.abs(r) < 2.5 * s
        if k2.sum() < 30 or (k2 == k).all(): break
        k = k2
    X = (Xg - xc) / 10; Y = (Yg - yc) / 10; return c[0] + c[1] * X + c[2] * Y + c[3] * X * X + c[4] * X * Y + c[5] * Y * Y
def _sky(v):
    for _ in range(6):
        m = np.median(v); d = 1.4826 * np.median(np.abs(v - m)) + 1e-9; v2 = v[np.abs(v - m) < 2.5 * d]
        if len(v2) < 20: break
        v = v2
    return float(np.median(v))
def _final(S, sd, tab, nx, ny, m, d, Q):
    xs = np.r_[C0, nx]; ys = np.r_[C0, ny]; x0, y0 = xs.copy(), ys.copy(); n = len(xs); wt = np.ones(d.size); f = 0.0
    for it in range(8):
        M, Mx, My = _render(tab, xs, ys, Xg[m], Yg[m], True)
        A = np.c_[M, Q]; c = np.linalg.lstsq(A * wt[:, None], d * wt, rcond=None)[0]; f = c[0]; fl = c[:n]; r = d - A @ c
        wt = np.sqrt(np.minimum(1.0, HUB / np.maximum(np.abs(r) / np.sqrt(sd ** 2 + (0.03 * (M @ np.maximum(fl, 0))) ** 2), 1e-9)))
        if 2 <= it < 7:
            idx = np.nonzero(fl > 0)[0]
            if len(idx) == 0: break
            J = np.c_[A, Mx[:, idx] * fl[idx], My[:, idx] * fl[idx]]; k2 = len(idx); na = A.shape[1]
            reg = np.r_[np.zeros(na), np.full(2 * k2, 1e-3 * np.abs(J).max())]
            st = np.linalg.lstsq(np.r_[J * wt[:, None], np.diag(reg)], np.r_[r * wt, np.zeros(na + 2 * k2)], rcond=None)[0]
            xs = xs.copy(); ys = ys.copy(); xs[idx] += np.clip(st[na:na + k2], -.3, .3); ys[idx] += np.clip(st[na + k2:], -.3, .3)
            xs = np.clip(xs, x0 - 1, x0 + 1); ys = np.clip(ys, y0 - 1, y0 + 1)
            ex, ey = xs[1:] - xs[0], ys[1:] - ys[0]; dd = np.hypot(ex, ey) + 1e-9; sc = np.maximum(1, DMIN / dd); xs[1:] = xs[0] + ex * sc; ys[1:] = ys[0] + ey * sc
    return f, xs[0], ys[0], r, c
def estimate(S, P, sd):
    tab, pn, bw, bq, Ws, PP = _prep(P); S = np.asarray(S, float)
    nx, ny = _clean(S, P, sd, tab, pn, bw, bq)
    m = RR <= RJ; x = (Xg[m] - C0) / 10; y = (Yg[m] - C0) / 10; d = S[m]; Q = np.c_[np.ones(d.size), x, y, x * x, x * y, y * y]
    f, xc, yc, r, c = _final(S, sd, tab, nx, ny, m, d, Q)
    res = np.zeros((N, N)); res[m] = r; snr = correlate(res, P, mode="constant") / (sd * pn)
    pk = (snr == maximum_filter(snr, 3)) & (snr > THR) & (RR <= RJ - 2) & (np.hypot(Xg - xc, Yg - yc) >= DMIN)
    j, i = np.nonzero(pk); new = []
    for q in np.argsort(-snr[j, i]):
        a, b = float(i[q]), float(j[q])
        if (len(nx) == 0 or np.all(np.hypot(nx - a, ny - b) > 1.5)) and all(np.hypot(a - u, b - v) > 1.5 for u, v in new): new.append((a, b))
    if new:
        nx = np.r_[nx, [a for a, b in new]]; ny = np.r_[ny, [b for a, b in new]]; f = _final(S, sd, tab, nx, ny, m, d, Q)[0]
    return float(f)
