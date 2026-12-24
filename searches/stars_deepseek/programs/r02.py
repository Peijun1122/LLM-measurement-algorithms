import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, correlate, maximum_filter
from scipy.signal import correlate2d

N = 48; C0 = 24.0; RW = 7; RD = 10; DMIN = 1.9; THR = 4.0
KS = 16; ROUNDS = 2; H = 5; SIGP = 0.8; MAXP = 36

CG = np.exp(np.linspace(np.log(0.3), np.log(1000.0), 25))
JREF = 12; JSTAT = 6; CA = 0.6; CB = 1.5
M = 2 * H + 1

Yg, Xg = np.mgrid[0:N, 0:N].astype(float)
WIN = (np.abs(Xg - C0) <= RW) & (np.abs(Yg - C0) <= RW)
DET = (np.abs(Xg - C0) <= RD) & (np.abs(Yg - C0) <= RD)
PX, PY = Xg[WIN], Yg[WIN]
QX, QY = Xg[DET], Yg[DET]
FX, FY = Xg.ravel(), Yg.ravel()
RR = np.hypot(Xg - C0, Yg - C0)
RING = (RR > 4.0) & (np.abs(Xg - C0) <= 19.0) & (np.abs(Yg - C0) <= 19.0)

BX = Xg[24 - H:25 + H, 24 - H:25 + H].ravel()
BY = Yg[24 - H:25 + H, 24 - H:25 + H].ravel()
BW = np.c_[np.ones(PX.size), (PX - C0) / RW, (PY - C0) / RW]
BGQ = np.c_[np.ones(QX.size), (QX - C0) / RW, (QY - C0) / RW]

_cache = {}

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
    Y, X = np.mgrid[-H:H + 1, -H:H + 1]
    dy = Y.ravel()[:, None] - Y.ravel()[None, :]
    dx = X.ravel()[:, None] - X.ravel()[None, :]
    K = A[c0 + dy.astype(int), c0 + dx.astype(int)] / A[c0, c0]
    lam, U = np.linalg.eigh(K)
    lam = np.maximum(lam, 0.0)
    _cache[key] = (tab, pn, lam, U)
    return _cache[key]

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
    def lk(arr):
        return ((arr[i, j] * (1.0 - b) + arr[i, j + 1] * b) * (1.0 - a)
                + (arr[i + 1, j] * (1.0 - b) + arr[i + 1, j + 1] * b) * a) * ok
    if deriv:
        return lk(T), -lk(Tx), -lk(Ty)
    return lk(T)

def _weights(pvec, c, lam, U):
    B = np.c_[pvec, np.ones(pvec.size)]
    UB = U.T @ B
    CiB = U @ (UB / (1.0 + c * lam)[:, None])
    Q = B.T @ CiB
    return CiB @ np.linalg.solve(Q + 1e-12 * np.eye(2), np.array([1.0, 0.0]))

def _peaks(img, P, pn, sd, xs, ys):
    snr = correlate(img, P, mode="constant") / (sd * pn + 1e-30)
    pk = (snr == maximum_filter(snr, 3)) & (snr > THR) & DET & (RR >= DMIN)
    jj, ii = np.nonzero(pk)
    order = np.argsort(-snr[jj, ii])
    out = []
    for q in order:
        a = float(ii[q]); b = float(jj[q])
        if len(xs) and np.hypot(xs[0] - a, ys[0] - b) <= DMIN:
            continue
        if len(xs) > 1 and np.any(np.hypot(xs[1:] - a, ys[1:] - b) <= 1.5):
            continue
        if any(np.hypot(a - c, b - e) <= 1.5 for c, e in out):
            continue
        out.append((a, b))
        if len(out) >= MAXP:
            break
    return out

def _fit(tab, d, xs, ys, its):
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    n = len(xs); x0 = xs.copy(); y0 = ys.copy()
    sol = None
    for it in range(its + 1):
        Mstar, Mx, My = _render(tab, xs, ys, PX, PY, True)
        A = np.c_[Mstar, BW]
        sol = np.linalg.lstsq(A, d, rcond=None)[0]
        f = sol[:n]
        if it == its:
            break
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
        rows = [J, R]
        tgts = [r, np.zeros(2 * k)]
        if idx[0] == 0:
            Rc = np.zeros((2, na + 2 * k))
            Rc[0, na] = 1.0 / SIGP
            Rc[1, na + k] = 1.0 / SIGP
            rows.append(Rc)
            tgts.append(np.array([-(xs[0] - C0) / SIGP,
                                  -(ys[0] - C0) / SIGP]))
        st = np.linalg.lstsq(np.vstack(rows), np.concatenate(tgts), rcond=None)[0]
        xs = xs.copy(); ys = ys.copy()
        xs[idx] += np.clip(st[na:na + k], -0.4, 0.4)
        ys[idx] += np.clip(st[na + k:na + 2 * k], -0.4, 0.4)
        xs = np.clip(xs, x0 - 1.5, x0 + 1.5)
        ys = np.clip(ys, y0 - 1.5, y0 + 1.5)
        xs[0] = np.clip(xs[0], C0 - 1.2, C0 + 1.2)
        ys[0] = np.clip(ys[0], C0 - 1.2, C0 + 1.2)
        if n > 1:
            ddx = xs[1:] - xs[0]; ddy = ys[1:] - ys[0]
            dd = np.hypot(ddx, ddy) + 1e-9
            fac = np.maximum(1.0, DMIN / dd)
            xs[1:] = xs[0] + ddx * fac
            ys[1:] = ys[0] + ddy * fac
    return xs, ys, sol

def _clean(S, P, sd, tab, pn):
    d = S[WIN]
    xs = np.array([C0]); ys = np.array([C0])
    med = np.median(S[DET])
    new = _peaks(S - med, P, pn, sd, xs, ys)
    sol = None
    for rnd in range(ROUNDS + 1):
        if new:
            xs = np.r_[xs, [a for a, b in new]]
            ys = np.r_[ys, [b for a, b in new]]
        xs, ys, sol = _fit(tab, d, xs, ys, 3 if len(xs) > 1 else 2)
        n = len(xs); f = sol[:n]
        keep = f > 0.5 * THR * sd / pn
        keep[0] = True
        if not keep.all():
            xs, ys = xs[keep], ys[keep]
            xs, ys, sol = _fit(tab, d, xs, ys, 0)
            n = len(xs); f = sol[:n]
        if rnd == ROUNDS:
            break
        model = _render(tab, xs, ys, QX, QY) @ f + BGQ @ sol[n:n + 3]
        res = np.zeros((N, N)); res[DET] = S[DET] - model
        new = _peaks(res, P, pn, sd, xs, ys)
        if not new:
            break
    n = len(xs); f = sol[:n]
    if n > 1:
        sub = (_render(tab, xs[1:], ys[1:], FX, FY) @ f[1:]).reshape(N, N)
        Cl = S - sub
    else:
        Cl = S.copy()
    return Cl, float(xs[0]), float(ys[0])

def estimate(S, P, sd):
    tab, pn, lam, U = _prep(P)
    S = np.asarray(S, float)
    Cl, cx, cy = _clean(S, P, sd, tab, pn)

    pvec = _render(tab, [cx], [cy], BX, BY)[:, 0]
    box = Cl[24 - H:25 + H, 24 - H:25 + H].ravel()

    wref = _weights(pvec, CG[JREF], lam, U)
    amp = box @ wref
    Pfull = _render(tab, [cx], [cy], FX, FY)[:, 0].reshape(N, N)
    Rs = Cl - amp * Pfull

    p0 = P[12 - H:13 + H, 12 - H:13 + H].ravel()
    wstat = _weights(p0, CG[JSTAT], lam, U)
    o = correlate(Rs, wstat.reshape(M, M), mode="nearest")[RING]
    t = 1.4826 * np.median(np.abs(o - np.median(o)))
    t = t / (sd * np.sqrt((wstat ** 2).sum()) + 1e-30)
    c = np.clip(CA * (t ** CB), CG[0], CG[-1])
    w = _weights(pvec, c, lam, U)
    return float(box @ w)
