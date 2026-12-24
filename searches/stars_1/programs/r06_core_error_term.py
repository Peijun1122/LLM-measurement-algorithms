"""r04 + a core-model-error term: the pixel covariance of the final whitened fit gets (EPS * flux * P_i)^2 on its diagonal (every real star differs from P
by a few percent in its core), so bright stars get broader, shape-tolerant weights while faint crowded stars keep the sharp crowding-optimal ones.
The broadening term of r02 is switched off (redundant). FFT matched filter for speed. Less cleaning: only neighbours that are clearly significant (matched-filter SNR > 6) and clearly separate (> 2.5 px from the centre) are found;
the rest of the crowd is left to the crowding covariance of the whitened fit. (Option DERIV adds linearised position freedom: no effect, left off.)
Joint whitened fit: neighbours inside the measuring box are fitted together with the central star under the crowding covariance (not pre-subtracted).
Built on r02: mismatch-aware neighbour search; only neighbours whose centres lie outside the box are subtracted beforehand.
(1) The central star (profile at the stamp centre plus a broadening term = Laplacian of P, held by a prior of KAPPA px^2 times its flux) and a plane are fitted
in a 15x15 window; neighbours are searched in the residual with a matched filter whose noise includes ALPHA times the model of the stars already fitted
(so the imperfect core of a bright star does not turn into false neighbours), fitted with bounded positions, and subtracted.
(2) The light is the generalized-least-squares amplitude of P + constant in the central 9x9 of the cleaned stamp. Pixel covariance = white noise
+ c * (profile autocorrelation) for unresolved stars, with c measured on the stamp itself (robust variance of the cleaned residual in a ring, minus the
white noise), + (KAPPA * flux)^2 * L L^T, the same broadening uncertainty as in (1): bright stars get broader, shape-tolerant weights, faint stars sharp ones."""
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, correlate, maximum_filter, laplace
from scipy.signal import correlate2d, fftconvolve
N = 48; C0 = 24.0; RW = 7; RD = 10; DMIN = 2.5; THR = 6.0; ROUNDS = 3; KS = 16
ALPHA = 0.02; KAPPA = 0.15; KAPPA_G = 0.0; H = 5; MARG = 1.0; JOINT = 1; DERIV = 0; EPS = 0.05; R1 = 5; R2 = 12; CMAX = 100.0; USE_SHAPE_CLEAN = 1; USE_SHAPE_GLS = 1; CFIX = -1.0
Yg, Xg = np.mgrid[0:N, 0:N].astype(float)
WIN = (np.abs(Xg - C0) <= RW) & (np.abs(Yg - C0) <= RW); DET = (np.abs(Xg - C0) <= RD) & (np.abs(Yg - C0) <= RD)
PX, PY = Xg[WIN], Yg[WIN]; QX, QY = Xg[DET], Yg[DET]; FX, FY = Xg.ravel(), Yg.ravel()
RR = np.hypot(Xg - C0, Yg - C0)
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
    if k in _c: return _c[k]
    if len(_c) > 4: _c.clear()
    C = spline_filter(np.pad(P, 3), order=3); n = P.shape[0] + 6
    g = np.arange(0, (n - 1) * KS + 1) / KS; GY, GX = np.meshgrid(g, g, indexing="ij")
    T = map_coordinates(C, [GY, GX], order=3, prefilter=False, mode="constant"); Ty, Tx = np.gradient(T, 1.0 / KS)
    tab = (T, Tx, Ty, P.shape[0] // 2 + 3)
    PP = np.zeros((N, N)); PP[12:37, 12:37] = P; LP = laplace(PP)
    base = lambda X, Y: np.c_[PP[Y.astype(int), X.astype(int)], LP[Y.astype(int), X.astype(int)], np.ones(X.size), X - C0, Y - C0]
    m = 2 * H + 1; A = correlate2d(P, P, mode="full"); cc = A.shape[0] // 2
    Yb, Xb = np.mgrid[-H:H + 1, -H:H + 1]; dy = Yb.ravel()[:, None] - Yb.ravel()[None]; dx = Xb.ravel()[:, None] - Xb.ravel()[None]
    K = A[cc + dy, cc + dx] / A[cc, cc]; box = (slice(24 - H, 25 + H), slice(24 - H, 25 + H))
    B = np.c_[PP[box].ravel(), np.ones(m * m)]; Lb = LP[box].ravel()
    _c[k] = (tab, np.sqrt((P ** 2).sum()), base(PX, PY), base(QX, QY), PP, LP, K, B, Lb, box); return _c[k]
def _fit(tab, base, d, xs, ys, its, lam):
    n = len(xs); x0, y0 = xs.copy(), ys.copy(); nb = base.shape[1]; reg = np.zeros(nb); reg[1] = lam
    for it in range(its + 1):
        if n: M, Mx, My = _render(tab, xs, ys, PX, PY, True); A = np.c_[base, M]
        else: A = base
        R = np.r_[np.zeros(A.shape[1] - nb)]
        sol = np.linalg.lstsq(np.r_[A, np.diag(np.r_[reg, R])], np.r_[d, np.zeros(A.shape[1])], rcond=None)[0]
        if it == its or n == 0: break
        f = sol[nb:]; r = d - A @ sol
        idx = np.nonzero((f > 0) & (np.abs(xs - C0) <= RW) & (np.abs(ys - C0) <= RW))[0]
        if len(idx) == 0: break
        J = np.c_[A, Mx[:, idx] * f[idx], My[:, idx] * f[idx]]; k2 = len(idx)
        lamv = np.r_[reg, np.zeros(A.shape[1] - nb), np.full(2 * k2, 1e-3 * np.abs(J).max())]
        st = np.linalg.lstsq(np.r_[J, np.diag(lamv)], np.r_[r, np.zeros(A.shape[1] + 2 * k2)], rcond=None)[0]
        na = A.shape[1]; xs = xs.copy(); ys = ys.copy()
        xs[idx] += np.clip(st[na:na + k2], -.4, .4); ys[idx] += np.clip(st[na + k2:], -.4, .4)
        xs = np.clip(xs, x0 - 1, x0 + 1); ys = np.clip(ys, y0 - 1, y0 + 1)
        dd = np.hypot(xs - C0, ys - C0) + 1e-9; sc = np.maximum(1, DMIN / dd); xs = C0 + (xs - C0) * sc; ys = C0 + (ys - C0) * sc
    return xs, ys, sol
def _clean(S, P, sd, pr):
    tab, pn, bw, bq, PP, LP = pr[:6]; d = S[WIN]; xs = np.zeros(0); ys = np.zeros(0); nb = bw.shape[1]
    if not USE_SHAPE_CLEAN: bw = bw.copy(); bq = bq.copy(); bw[:, 1] = 0; bq[:, 1] = 0
    f0 = max(np.linalg.lstsq(np.c_[bw[:, 0], bw[:, 2:]], d, rcond=None)[0][0], 0)
    for rnd in range(ROUNDS + 1):
        lam = sd / (KAPPA * max(f0, 3 * sd / pn))
        xs, ys, sol = _fit(tab, bw, d, xs, ys, 4 if len(xs) else 0, lam); f0 = max(sol[0], 0)
        if len(xs):
            keep = sol[nb:] > 0.5 * THR * sd / pn
            if not keep.all(): xs, ys = xs[keep], ys[keep]; xs, ys, sol = _fit(tab, bw, d, xs, ys, 0, lam)
        if rnd == ROUNDS: break
        Mq = _render(tab, xs, ys, QX, QY) if len(xs) else np.zeros((QX.size, 0))
        res = np.zeros((N, N)); res[DET] = S[DET] - bq @ sol[:nb] - Mq @ sol[nb:]
        mm = np.zeros((N, N)); mm[DET] = (ALPHA * (bq[:, 0] * max(sol[0], 0) + Mq @ np.maximum(sol[nb:], 0))) ** 2
        snr = fftconvolve(res, P[::-1, ::-1], mode="same") / np.sqrt((sd * pn) ** 2 + np.maximum(fftconvolve(mm, (P ** 2)[::-1, ::-1], mode="same"), 0))
        pk = (snr == maximum_filter(snr, 3)) & (snr > THR) & DET & (RR >= DMIN)
        j, i = np.nonzero(pk); o = np.argsort(-snr[j, i]); new = []
        for q in o:
            a, b = float(i[q]), float(j[q])
            if (len(xs) == 0 or np.all(np.hypot(xs - a, ys - b) > 1.5)) and all(np.hypot(a - c, b - e) > 1.5 for c, e in new): new.append((a, b))
        if not new: break
        xs = np.r_[xs, [a for a, b in new]]; ys = np.r_[ys, [b for a, b in new]]
    return xs, ys, sol
def _w(K, B, Lb, c, a):
    C = np.eye(len(Lb)) + c * K + a * np.outer(Lb, Lb); Ci = np.linalg.solve(C, B); return (Ci @ np.linalg.inv(B.T @ Ci))[:, 0]
def estimate(S, P, sd):
    pr = _prep(P); S = np.asarray(S, float); K, B, Lb, box = pr[6:]; PP = pr[4]; tab = pr[0]; nb = pr[2].shape[1]
    xs, ys, sol = _clean(S, P, sd, pr); fl = sol[nb:]
    inb = (np.abs(xs - C0) <= H + MARG) & (np.abs(ys - C0) <= H + MARG) if JOINT else np.zeros(len(xs), bool)
    Cl = S.copy()
    if (~inb).any(): Cl -= (_render(tab, xs[~inb], ys[~inb], FX, FY) @ fl[~inb]).reshape(N, N)
    f = max(sol[0], 0)
    if CFIX >= 0: c = CFIX
    else:
        R = Cl - f * PP
        if inb.any(): R = R - (_render(tab, xs[inb], ys[inb], FX, FY) @ fl[inb]).reshape(N, N)
        r = R[(RR >= R1) & (RR < R2)]; c = float(np.clip((1.4826 * np.median(np.abs(r - np.median(r)))) ** 2 / sd ** 2 - 1, 0, CMAX))
    d = Cl[box].ravel(); bx, by = Xg[box].ravel(), Yg[box].ravel()
    Bf = np.c_[B, _render(tab, xs[inb], ys[inb], bx, by)] if inb.any() else B
    if DERIV:
        _, gx, gy = _render(tab, np.array([C0]), np.array([C0]), bx, by, True); Bf = np.c_[Bf, gx, gy]
    for _ in range(2):
        a = (KAPPA_G * max(f, 0) / sd) ** 2
        C = np.eye(len(Lb)) + c * K + a * np.outer(Lb, Lb) + np.diag((EPS * max(f, 0) / sd * B[:, 0]) ** 2); Ci = np.linalg.solve(C, Bf)
        f = float(np.linalg.solve(Bf.T @ Ci, Ci.T @ d)[0])
    return f
