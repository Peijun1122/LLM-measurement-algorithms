import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, correlate, maximum_filter
from scipy.signal import correlate2d

N = 48; C0 = 24.0
RW = 7; RD = 10; DMIN = 1.9; THR = 4.0; KS = 16; ROUNDS = 3
H = 5; M = 2 * H + 1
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

_c = {}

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
    if key in _c:
        return _c[key]
    if len(_c) > 4:
        _c.clear()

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
    yy, xx = np.mgrid[-H:H + 1, -H:H + 1].astype(int)
    dy = yy.ravel()[:, None] - yy.ravel()[None, :]
    dx = xx.ravel()[:, None] - xx.ravel()[None, :]
    K = A[c0 + dy, c0 + dx] / A[c0, c0]
    K = 0.5 * (K + K.T)
    lam, U = np.linalg.eigh(K)
    lam = np.maximum(lam, 0.0)

    pbox = P[12 - H:13 + H, 12 - H:13 + H].ravel()
    B = np.c_[pbox, np.ones(M * M)]
    UB = U.T @ B
    Ws = []
    e0 = np.array([1.0, 0.0])
    for cl in CG:
        CiB = U @ (UB / (1.0 + cl * lam)[:, None])
        Q = B.T @ CiB
        Ws.append(CiB @ np.linalg.solve(Q + 1e-12 * np.eye(2), e0))
    Ws = np.asarray(Ws)

    one = np.array([C0])
    bw = np.c_[_render(tab, one, one, PX, PY)[:, 0],
               np.ones(PX.size), PX - C0, PY - C0]
    bq = np.c_[_render(tab, one, one, QX, QY)[:, 0],
               np.ones(QX.size), QX - C0, QY - C0]

    PP = np.zeros((N, N))
    PP[12:37, 12:37] = P

    oy, ox = np.mgrid[-H:H + 1, -H:H + 1].astype(float)
    BXX = ox.ravel() + C0
    BYY = oy.ravel() + C0

    ret = (tab, pn, bw, bq, Ws, PP, K, BXX, BYY, pbox)
    _c[key] = ret
    return ret

def _fit(tab, base, d, xs, ys, its):
    n = len(xs)
    x0, y0 = xs.copy(), ys.copy()
    nb = base.shape[1]
    sol = None
    for it in range(its + 1):
        if n:
            MM, Mx, My = _render(tab, xs, ys, PX, PY, True)
            A = np.c_[base, MM]
        else:
            A = base
        sol = np.linalg.lstsq(A, d, rcond=None)[0]
        if it == its or n == 0:
            break
        f = sol[nb:]
        r = d - A @ sol
        idx = np.nonzero((f > 0) & (np.abs(xs - C0) <= RW)
                         & (np.abs(ys - C0) <= RW))[0]
        if len(idx) == 0:
            break
        na = A.shape[1]; k2 = len(idx)
        J = np.c_[A, Mx[:, idx] * f[idx], My[:, idx] * f[idx]]
        lam = 1e-3 * max(np.abs(J).max(), 1e-9)
        Rg = np.zeros((2 * k2, na + 2 * k2))
        for q in range(2 * k2):
            Rg[q, na + q] = lam
        st = np.linalg.lstsq(np.r_[J, Rg], np.r_[r, np.zeros(2 * k2)], rcond=None)[0]
        xs = xs.copy(); ys = ys.copy()
        xs[idx] += np.clip(st[na:na + k2], -0.4, 0.4)
        ys[idx] += np.clip(st[na + k2:na + 2 * k2], -0.4, 0.4)
        xs = np.clip(xs, x0 - 1.0, x0 + 1.0)
        ys = np.clip(ys, y0 - 1.0, y0 + 1.0)
        ddx = xs - C0; ddy = ys - C0
        dd = np.hypot(ddx, ddy) + 1e-9
        sc = np.maximum(1.0, DMIN / dd)
        xs = C0 + ddx * sc
        ys = C0 + ddy * sc
    return xs, ys, sol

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
        if any(np.hypot(a - cc, b - ee) <= 1.5 for cc, ee in out):
            continue
        out.append((a, b))
    return out

def _clean(S, P, sd, tab, pn, bw, bq):
    d = S[WIN]
    xs = np.zeros(0); ys = np.zeros(0)
    nb = bw.shape[1]
    sol = np.zeros(nb)
    for rnd in range(ROUNDS + 1):
        xs, ys, sol = _fit(tab, bw, d, xs, ys, 4 if len(xs) else 0)
        if len(xs):
            keep = sol[nb:] > 0.5 * THR * sd / pn
            if not keep.all():
                xs, ys = xs[keep], ys[keep]
                xs, ys, sol = _fit(tab, bw, d, xs, ys, 0)
        if rnd == ROUNDS:
            break
        f = sol[nb:]
        res = np.zeros((N, N))
        model = bq @ sol[:nb]
        if len(xs):
            model = model + _render(tab, xs, ys, QX, QY) @ f
        res[DET] = S[DET] - model
        new = _peaks(res, P, pn, sd, xs, ys)
        if not new:
            break
        xs = np.r_[xs, [a for a, b in new]]
        ys = np.r_[ys, [b for a, b in new]]
    if len(xs):
        f = sol[nb:]
        Cl = S - (_render(tab, xs, ys, FX, FY) @ f).reshape(N, N)
    else:
        Cl = S.copy()
    return Cl, xs, ys, sol

def _masked_weights(good, c, K, pbox):
    Km = K[np.ix_(good, good)]
    lam, U = np.linalg.eigh(Km)
    lam = np.maximum(lam, 0.0)
    pm = pbox[good]
    B = np.c_[pm, np.ones(pm.size)]
    CiB = U @ ((U.T @ B) / (1.0 + c * lam)[:, None])
    Q = B.T @ CiB
    return CiB @ np.linalg.solve(Q + 1e-12 * np.eye(2), np.array([1.0, 0.0]))

def estimate(S, P, sd):
    tab, pn, bw, bq, Ws, PP, K, BXX, BYY, pbox = _prep(P)
    S = np.asarray(S, float)
    sd = float(sd)
    if not np.isfinite(sd) or sd <= 0:
        sd = 1e-12

    one = np.array([C0])
    Cl, xs, ys, sol = _clean(S, P, sd, tab, pn, bw, bq)
    box = Cl[24 - H:25 + H, 24 - H:25 + H].ravel()

    wstat = Ws[JSTAT].reshape(M, M)
    Rs = Cl - (box @ Ws[JREF]) * PP
    o = correlate(Rs, wstat, mode="nearest")[RING]
    t = 1.4826 * np.median(np.abs(o - np.median(o)))
    t = t / (sd * np.sqrt((wstat ** 2).sum()) + 1e-30)
    c = float(np.clip(CA * (t ** CB), CG[0], CG[-1]))
    j = int(np.round((np.log(c) - np.log(CG[0])) /
                     (np.log(CG[1]) - np.log(CG[0]))))
    j = int(np.clip(j, 0, len(CG) - 1))

    good = np.ones(M * M, bool)
    nb = 4
    if len(xs) and sol.size >= nb + len(xs):
        f0 = float(sol[0])
        floor = 1.5 * THR * sd / pn
        scale = max(f0, floor)
        fs = np.asarray(sol[nb:nb + len(xs)], float)
        order = np.argsort(-fs)
        for idx in order[:8]:
            fi = float(fs[idx])
            if not np.isfinite(fi) or fi <= 0.6 * scale:
                continue
            xi = float(xs[idx]); yi = float(ys[idx])
            if abs(xi - C0) > H + 1.8 or abs(yi - C0) > H + 1.8:
                continue
            ng = good & (np.hypot(BXX - xi, BYY - yi) > 1.8)
            if ng.sum() >= 60 and ng.sum() < good.sum():
                good = ng

    if good.all():
        return float(box @ Ws[j])
    w = _masked_weights(good, float(CG[j]), K, pbox)
    return float(box[good] @ w)
