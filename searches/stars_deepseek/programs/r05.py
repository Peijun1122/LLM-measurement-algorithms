import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, correlate, maximum_filter
from scipy.signal import correlate2d

N = 48; C0 = 24.0
RW = 7; RD = 10; DMIN = 1.9; THR = 4.0
KS = 16; ROUNDS = 3
H = 5; M = 2 * H + 1

CG = np.exp(np.linspace(np.log(0.3), np.log(1000.0), 25))
JREF = 12; JSTAT = 6; CA = 0.6; CB = 1.5

Yg, Xg = np.mgrid[0:N, 0:N].astype(float)
WIN = (np.abs(Xg - C0) <= RW) & (np.abs(Yg - C0) <= RW)
DET = (np.abs(Xg - C0) <= RD) & (np.abs(Yg - C0) <= RD)
SMALL = (np.abs(Xg - C0) <= 3.0) & (np.abs(Yg - C0) <= 3.0)

PX, PY = Xg[WIN], Yg[WIN]
QX, QY = Xg[DET], Yg[DET]
FX, FY = Xg.ravel(), Yg.ravel()
SX, SY = Xg[SMALL], Yg[SMALL]
RR = np.hypot(Xg - C0, Yg - C0)
RING = (RR > 4.0) & (np.abs(Xg - C0) <= 19.0) & (np.abs(Yg - C0) <= 19.0)

BX = Xg[24 - H:25 + H, 24 - H:25 + H].ravel()
BY = Yg[24 - H:25 + H, 24 - H:25 + H].ravel()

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
    yy, xx = np.mgrid[-H:H + 1, -H:H + 1]
    dy = yy.ravel()[:, None] - yy.ravel()[None, :]
    dx = xx.ravel()[:, None] - xx.ravel()[None, :]
    Ks = A[c0 + dy.astype(int), c0 + dx.astype(int)] / A[c0, c0]
    lam, U = np.linalg.eigh(Ks)
    lam = np.maximum(lam, 0.0)

    B = np.c_[P[12 - H:13 + H, 12 - H:13 + H].ravel(), np.ones(M * M)]
    UB = U.T @ B
    Ws = []
    for cl in CG:
        CiB = U @ (UB / (1.0 + cl * lam)[:, None])
        Qm = B.T @ CiB
        w = CiB @ np.linalg.solve(Qm + 1e-12 * np.eye(2), np.array([1.0, 0.0]))
        Ws.append(w)
    Ws = np.asarray(Ws)

    ret = (tab, pn, lam, U, Ws)
    _cache[key] = ret
    return ret

def _weights(pvec, c, lam, U):
    B = np.c_[pvec, np.ones(pvec.size)]
    CiB = U @ ((U.T @ B) / (1.0 + c * lam)[:, None])
    Qm = B.T @ CiB
    return CiB @ np.linalg.solve(Qm + 1e-12 * np.eye(2), np.array([1.0, 0.0]))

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

def _fit(tab, base, d, xs, ys, its, cx0=C0, cy0=C0):
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    n = len(xs); x0, y0 = xs.copy(), ys.copy()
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
        sc = 1e-3 * max(np.abs(J).max(), 1e-9)
        R = np.zeros((2 * k2, na + 2 * k2))
        for q in range(2 * k2):
            R[q, na + q] = sc
        st = np.linalg.lstsq(np.r_[J, R], np.r_[r, np.zeros(2 * k2)], rcond=None)[0]
        xs = xs.copy(); ys = ys.copy()
        xs[idx] += np.clip(st[na:na + k2], -0.4, 0.4)
        ys[idx] += np.clip(st[na + k2:na + 2 * k2], -0.4, 0.4)
        xs = np.clip(xs, x0 - 1.0, x0 + 1.0)
        ys = np.clip(ys, y0 - 1.0, y0 + 1.0)
        ddx = xs - cx0; ddy = ys - cy0
        dd = np.hypot(ddx, ddy) + 1e-9
        fac = np.maximum(1.0, DMIN / dd)
        xs = cx0 + ddx * fac; ys = cy0 + ddy * fac
    return xs, ys, sol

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
        f = np.zeros(0)
        Cl = S.copy()
    return Cl, xs, ys, f

def _center(Cl, tab, sd, init=(C0, C0), nits=3):
    cx, cy = float(init[0]), float(init[1])
    y = Cl[SMALL]
    floor = max(float(sd), 1e-9)
    for _ in range(nits):
        MM, Mx, My = _render(tab, [cx], [cy], SX, SY, True)
        A = np.c_[MM[:, 0], np.ones(SX.size), SX - C0, SY - C0]
        sol = np.linalg.lstsq(A, y, rcond=None)[0]
        a = float(sol[0])
        if not np.isfinite(a) or a <= 0.0:
            break
        r = y - A @ sol
        med = np.median(r)
        mad = 1.4826 * np.median(np.abs(r - med))
        sc = max(floor, mad)
        fac = np.sqrt(np.minimum(1.0, (3.0 * sc) / (np.abs(r) + 1e-12)))
        J = np.c_[A, a * Mx[:, 0], a * My[:, 0]]
        sigp = 0.28
        wp = sc / sigp
        Jw = J * fac[:, None]
        rw = r * fac
        R = np.zeros((2, J.shape[1]))
        R[0, -2] = wp; R[1, -1] = wp
        tgt = np.array([-wp * (cx - C0), -wp * (cy - C0)])
        st = np.linalg.lstsq(np.vstack([Jw, R]), np.concatenate([rw, tgt]), rcond=None)[0]
        ncx = np.clip(cx + np.clip(st[-2], -0.35, 0.35), C0 - 1.0, C0 + 1.0)
        ncy = np.clip(cy + np.clip(st[-1], -0.35, 0.35), C0 - 1.0, C0 + 1.0)
        if np.hypot(ncx - cx, ncy - cy) < 1e-3:
            cx, cy = ncx, ncy
            break
        cx, cy = ncx, ncy
    return cx, cy

def estimate(S, P, sd):
    tab, pn, lam, U, Ws = _prep(P)
    S = np.asarray(S, float)
    sd = float(sd) if sd > 0 else 1e-12
    one = np.array([C0])

    bw = np.c_[_render(tab, one, one, PX, PY)[:, 0],
               np.ones(PX.size), PX - C0, PY - C0]
    bq = np.c_[_render(tab, one, one, QX, QY)[:, 0],
               np.ones(QX.size), QX - C0, QY - C0]

    Cl, xs, ys, f = _clean(S, P, sd, tab, pn, bw, bq)
    cx, cy = _center(Cl, tab, sd, init=(C0, C0), nits=3)

    Cl2 = Cl; xs2 = xs; ys2 = ys; f2 = f
    if len(xs):
        bw2 = np.c_[_render(tab, [cx], [cy], PX, PY)[:, 0],
                    np.ones(PX.size), PX - C0, PY - C0]
        xs2, ys2, sol2 = _fit(tab, bw2, S[WIN], xs, ys, 1, cx, cy)
        f2 = sol2[bw2.shape[1]:]
        keep = f2 > 0.5 * THR * sd / pn
        if not keep.all():
            xs2, ys2 = xs2[keep], ys2[keep]
            xs2, ys2, sol2 = _fit(tab, bw2, S[WIN], xs2, ys2, 0, cx, cy)
            f2 = sol2[bw2.shape[1]:]
        if len(xs2):
            Cl2 = S - (_render(tab, xs2, ys2, FX, FY) @ f2).reshape(N, N)
        else:
            Cl2 = S.copy()

    cx, cy = _center(Cl2, tab, sd, init=(cx, cy), nits=2)

    box = Cl2[24 - H:25 + H, 24 - H:25 + H].ravel()
    pvec = _render(tab, [cx], [cy], BX, BY)[:, 0]

    wref = _weights(pvec, CG[JREF], lam, U)
    amp_ref = box @ wref
    Pfull = _render(tab, [cx], [cy], FX, FY)[:, 0].reshape(N, N)
    Rs = Cl2 - amp_ref * Pfull

    wstat = Ws[JSTAT].reshape(M, M)
    o = correlate(Rs, wstat, mode="nearest")[RING]
    t = 1.4826 * np.median(np.abs(o - np.median(o)))
    t = t / (sd * np.sqrt((wstat ** 2).sum()) + 1e-30)
    c = float(np.clip(CA * (t ** CB), CG[0], CG[-1]))

    wfinal = _weights(pvec, c, lam, U)
    return float(box @ wfinal)
