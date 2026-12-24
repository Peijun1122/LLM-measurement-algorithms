import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, correlate, maximum_filter
from scipy.signal import correlate2d

N = 48; C0 = 24.0
RW = 8; RD = 12; DMIN = 2.0; THR = 4.0
KS = 16; ROUNDS = 3
H = 5                    # clutter-statistic filter box
HF = 7                   # final joint-GLS window: 15x15
MF = 2 * HF + 1

CG = np.exp(np.linspace(np.log(0.3), np.log(1000.0), 25))
JREF = 12; JSTAT = 6; CA = 0.6; CB = 1.5

Yg, Xg = np.mgrid[0:N, 0:N].astype(float)
WIN = (np.abs(Xg - C0) <= RW) & (np.abs(Yg - C0) <= RW)
DET = (np.abs(Xg - C0) <= RD) & (np.abs(Yg - C0) <= RD)
PX, PY = Xg[WIN], Yg[WIN]
QX, QY = Xg[DET], Yg[DET]
FX, FY = Xg.ravel(), Yg.ravel()
RR = np.hypot(Xg - C0, Yg - C0)
RING = (RR > 4.0) & (np.abs(Xg - C0) <= 19.0) & (np.abs(Yg - C0) <= 19.0)

BX, BY = Xg[24 - HF:25 + HF, 24 - HF:25 + HF].ravel(), \
         Yg[24 - HF:25 + HF, 24 - HF:25 + HF].ravel()

_cache = {}

def _render(tab, xs, ys, X, Y, deriv=False):
    T, Tx, Ty, c = tab
    L = T.shape[0] - 1
    xs = np.atleast_1d(np.asarray(xs, float))
    ys = np.atleast_1d(np.asarray(ys, float))
    u = (Y[:, None] - ys[None, :] + c) * KS
    v = (X[:, None] - xs[None, :] + c) * KS
    ok = (u >= 0) & (u < L) & (v >= 0) & (v < L)
    u = np.clip(u, 0.0, L - 1e-6)
    v = np.clip(v, 0.0, L - 1e-6)
    i = u.astype(int); j = v.astype(int)
    a = u - i; b = v - j
    def lk(A):
        return ((A[i, j] * (1.0 - b) + A[i, j + 1] * b) * (1.0 - a)
                + (A[i + 1, j] * (1.0 - b) + A[i + 1, j + 1] * b) * a) * ok
    if deriv:
        return lk(T), -lk(Tx), -lk(Ty)
    return lk(T)

def _prep(P):
    key = P.tobytes()
    if key in _cache:
        return _cache[key]
    if len(_cache) > 4:
        _cache.clear()

    C = spline_filter(np.pad(P, 3), order=3)
    n = P.shape[0] + 6
    g = np.arange(0, (n - 1) * KS + 1) / KS
    GY, GX = np.meshgrid(g, g, indexing="ij")
    T = map_coordinates(C, [GY, GX], order=3, prefilter=False, mode="constant")
    Ty, Tx = np.gradient(T, 1.0 / KS)
    tab = (T, Tx, Ty, P.shape[0] // 2 + 3)
    pn = np.sqrt((P ** 2).sum()) + 1e-30

    A = correlate2d(P, P, mode="full")
    c0 = A.shape[0] // 2

    # Precomputed filters for estimating the unresolved-star clutter scale.
    m = 2 * H + 1
    Y, X = np.mgrid[-H:H + 1, -H:H + 1]
    dy = Y.ravel()[:, None] - Y.ravel()[None, :]
    dx = X.ravel()[:, None] - X.ravel()[None, :]
    Ks = A[c0 + dy.astype(int), c0 + dx.astype(int)] / A[c0, c0]
    lam_s, U_s = np.linalg.eigh(Ks)
    lam_s = np.maximum(lam_s, 0.0)
    Bs = np.c_[P[12 - H:13 + H, 12 - H:13 + H].ravel(), np.ones(m * m)]
    UBs = U_s.T @ Bs
    Ws = []
    for cl in CG:
        CiB = U_s @ (UBs / (1.0 + cl * lam_s)[:, None])
        Qm = Bs.T @ CiB
        Ws.append(CiB @ np.linalg.solve(Qm + 1e-12 * np.eye(2), np.array([1.0, 0.0])))
    Ws = np.asarray(Ws)

    # Covariance operator for the 15x15 final joint fit.
    Yf, Xf = np.mgrid[-HF:HF + 1, -HF:HF + 1]
    dyf = Yf.ravel()[:, None] - Yf.ravel()[None, :]
    dxf = Xf.ravel()[:, None] - Xf.ravel()[None, :]
    Kf = A[c0 + dyf.astype(int), c0 + dxf.astype(int)] / A[c0, c0]
    lam_f, U_f = np.linalg.eigh(Kf)
    lam_f = np.maximum(lam_f, 0.0)

    PP = np.zeros((N, N))
    PP[12:37, 12:37] = P
    ret = (tab, pn, Ws, PP, lam_f, U_f)
    _cache[key] = ret
    return ret

def _peaks(res, P, pn, sd, xs, ys):
    snr = correlate(res, P, mode="constant") / (sd * pn + 1e-30)
    pk = (snr == maximum_filter(snr, 3)) & (snr > THR) & DET & (RR >= DMIN)
    jj, ii = np.nonzero(pk)
    order = np.argsort(-snr[jj, ii])
    out = []
    for q in order:
        a = float(ii[q]); b = float(jj[q])
        if len(xs) and np.any(np.hypot(xs - a, ys - b) <= 1.5):
            continue
        if any(np.hypot(a - c, b - e) <= 1.5 for c, e in out):
            continue
        out.append((a, b))
    return out

def _fit(tab, base, d, xs, ys, its):
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    n = len(xs); x0 = xs.copy(); y0 = ys.copy()
    sol = None
    for it in range(its + 1):
        if n:
            M, Mx, My = _render(tab, xs, ys, PX, PY, True)
            A = np.c_[base, M]
        else:
            A = base
        sol = np.linalg.lstsq(A, d, rcond=None)[0]
        if it == its or n == 0:
            break
        f = sol[base.shape[1]:]
        r = d - A @ sol
        idx = np.nonzero((f > 0) & (np.abs(xs - C0) <= RW + 2)
                         & (np.abs(ys - C0) <= RW + 2))[0]
        if len(idx) == 0:
            break
        na = A.shape[1]; k = len(idx)
        J = np.c_[A, Mx[:, idx] * f[idx], My[:, idx] * f[idx]]
        sc = 1e-3 * max(np.abs(J).max(), 1e-9)
        R = np.zeros((2 * k, na + 2 * k))
        for q in range(2 * k):
            R[q, na + q] = sc
        st = np.linalg.lstsq(np.r_[J, R], np.r_[r, np.zeros(2 * k)], rcond=None)[0]
        xs = xs.copy(); ys = ys.copy()
        xs[idx] += np.clip(st[na:na + k], -0.4, 0.4)
        ys[idx] += np.clip(st[na + k:na + 2 * k], -0.4, 0.4)
        xs = np.clip(xs, x0 - 1.0, x0 + 1.0)
        ys = np.clip(ys, y0 - 1.0, y0 + 1.0)
        if n:
            ddx = xs - C0; ddy = ys - C0
            dd = np.hypot(ddx, ddy) + 1e-9
            fac = np.maximum(1.0, DMIN / dd)
            xs = C0 + ddx * fac; ys = C0 + ddy * fac
    return xs, ys, sol

def _clean(S, P, sd, tab, pn, bw, bq):
    d = S[WIN]
    xs = np.zeros(0); ys = np.zeros(0)
    nb = bw.shape[1]
    for rnd in range(ROUNDS + 1):
        xs, ys, sol = _fit(tab, bw, d, xs, ys, 4 if len(xs) else 0)
        if len(xs):
            keep = sol[nb:] > 0.5 * THR * sd / pn
            if not keep.all():
                xs, ys = xs[keep], ys[keep]
                xs, ys, sol = _fit(tab, bw, d, xs, ys, 0)
        if rnd == ROUNDS:
            break
        res = np.zeros((N, N))
        res[DET] = S[DET] - bq @ sol[:nb] - (
            _render(tab, xs, ys, QX, QY) @ sol[nb:] if len(xs) else 0.0)
        new = _peaks(res, P, pn, sd, xs, ys)
        if not new:
            break
        xs = np.r_[xs, [a for a, b in new]]
        ys = np.r_[ys, [b for a, b in new]]
    if len(xs):
        f = sol[nb:]
        model = (_render(tab, xs, ys, FX, FY) @ f).reshape(N, N)
        Cl = S - model
    else:
        Cl = S.copy(); f = np.zeros(0)
    return Cl, xs, ys, f

def estimate(S, P, sd):
    tab, pn, Ws, PP, lam_f, U_f = _prep(P)
    S = np.asarray(S, float)
    sd = float(sd) if sd > 0 else 1e-12

    one = np.array([C0])
    bw = np.c_[_render(tab, one, one, PX, PY)[:, 0],
               np.ones(PX.size), PX - C0, PY - C0]
    bq = np.c_[_render(tab, one, one, QX, QY)[:, 0],
               np.ones(QX.size), QX - C0, QY - C0]

    Cl, xs, ys, f = _clean(S, P, sd, tab, pn, bw, bq)

    # Robust clutter scale from the cleaned stamp, as in the statistical filter.
    boxc = Cl[24 - H:25 + H, 24 - H:25 + H].ravel()
    Rs = Cl - (boxc @ Ws[JREF]) * PP
    wstat = Ws[JSTAT].reshape(2 * H + 1, 2 * H + 1)
    o = correlate(Rs, wstat, mode="nearest")[RING]
    t = 1.4826 * np.median(np.abs(o - np.median(o)))
    t = t / (sd * np.sqrt((wstat ** 2).sum()) + 1e-30)
    c = float(np.clip(CA * (t ** CB), CG[0], CG[-1]))

    # Distant neighbours are subtracted; near neighbours are re-estimated jointly.
    if len(xs):
        dist = np.hypot(xs - C0, ys - C0)
        near = dist <= HF + 0.5
        far = ~near
    else:
        near = np.zeros(0, bool); far = np.zeros(0, bool)

    if np.any(far):
        sub = (_render(tab, xs[far], ys[far], FX, FY) @ f[far]).reshape(N, N)
        D = S - sub
    else:
        D = S

    y = D[24 - HF:25 + HF, 24 - HF:25 + HF].ravel()
    cen = _render(tab, one, one, BX, BY)[:, 0]
    cols = [cen]
    if np.any(near):
        cols.append(_render(tab, xs[near], ys[near], BX, BY))
    cols.append(np.ones(BX.size))
    cols.append((BX - C0) / HF)
    cols.append((BY - C0) / HF)
    B = np.column_stack(cols)

    # Whiten by C^{-1/2} = U diag(1/sqrt(1+c*lambda)) U^T and solve jointly.
    ws = 1.0 / np.sqrt(1.0 + c * lam_f)
    Bt = (U_f.T @ B) * ws[:, None]
    yt = (U_f.T @ y) * ws
    beta = np.linalg.lstsq(Bt, yt, rcond=None)[0]
    return float(beta[0])
