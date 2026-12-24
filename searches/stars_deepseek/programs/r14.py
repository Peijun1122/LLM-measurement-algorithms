import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, correlate, maximum_filter
from scipy.signal import correlate2d

N = 48; C0 = 24.0
RW = 7; INNER_SQ = 6.0; DMIN = 1.9; THR_IN = 4.0; ROUNDS = 3
KS = 16; H = 5; M = 2 * H + 1; M2 = M * M
THR_OUT = 5.0; RMAX = 16.0; MAX_OUT = 36; MAX_REF = 12

CG = np.exp(np.linspace(np.log(0.3), np.log(1000.0), 25))
JREF = 12; JSTAT = 6; CA = 0.6; CB = 1.5

Yg, Xg = np.mgrid[0:N, 0:N].astype(float)
RR = np.hypot(Xg - C0, Yg - C0)
WIN = (np.abs(Xg - C0) <= RW) & (np.abs(Yg - C0) <= RW)
DET = (np.abs(Xg - C0) <= INNER_SQ) & (np.abs(Yg - C0) <= INNER_SQ)
PX, PY = Xg[WIN], Yg[WIN]
QX, QY = Xg[DET], Yg[DET]
FX, FY = Xg.ravel(), Yg.ravel()
RING = (RR > 4.0) & (np.abs(Xg - C0) <= 19.0) & (np.abs(Yg - C0) <= 19.0)

OUTMASK = (((np.abs(Xg - C0) > INNER_SQ + 0.5) |
            (np.abs(Yg - C0) > INNER_SQ + 0.5)) &
           (RR <= RMAX) & (Xg > 1) & (Xg < N - 2) &
           (Yg > 1) & (Yg < N - 2))

xn = (Xg - C0) / 24.0; yn = (Yg - C0) / 24.0
POLY = np.column_stack([xn.ravel() ** i * yn.ravel() ** j
                        for i in range(4) for j in range(4 - i)])
FITM = (np.abs(Xg - C0) <= 18.0) & (np.abs(Yg - C0) <= 18.0)
FXF, FYF = Xg[FITM], Yg[FITM]
PFIT = POLY[FITM.ravel()]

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
    key = np.asarray(P, float).tobytes()
    if key in _cache:
        return _cache[key]
    if len(_cache) > 4:
        _cache.clear()

    P = np.asarray(P, float)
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
    B = np.c_[pbox, np.ones(M2)]
    UB = U.T @ B
    Ws = []
    e0 = np.array([1.0, 0.0])
    for cl in CG:
        CiB = U @ (UB / (1.0 + cl * lam)[:, None])
        Qm = B.T @ CiB
        Ws.append(CiB @ np.linalg.solve(Qm + 1e-12 * np.eye(2), e0))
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
    _cache[key] = ret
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
        lam_r = 1e-3 * max(np.abs(J).max(), 1e-9)
        Rg = np.zeros((2 * k2, na + 2 * k2))
        for q in range(2 * k2):
            Rg[q, na + q] = lam_r
        st = np.linalg.lstsq(np.r_[J, Rg],
                             np.r_[r, np.zeros(2 * k2)], rcond=None)[0]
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

def _peaks_inner(res, P, pn, sd, xs, ys):
    snr = correlate(res, P, mode="constant") / (sd * pn + 1e-30)
    pk = (snr == maximum_filter(snr, 3)) & (snr > THR_IN) & DET & (RR >= DMIN)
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

def _clean_inner(S, P, sd, tab, pn, bw, bq):
    d = S[WIN]
    xs = np.zeros(0); ys = np.zeros(0)
    nb = bw.shape[1]
    sol = np.zeros(nb)
    for rnd in range(ROUNDS + 1):
        xs, ys, sol = _fit(tab, bw, d, xs, ys, 4 if len(xs) else 0)
        if len(xs):
            keep = sol[nb:] > 0.5 * THR_IN * sd / pn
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
        new = _peaks_inner(res, P, pn, sd, xs, ys)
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

def _robust_bg(img):
    y = img.ravel()
    base_mask = (RR.ravel() > 8.0)
    mask = base_mask.copy()
    if mask.sum() < 400:
        mask = np.ones(y.size, bool)
    beta = np.zeros(POLY.shape[1])
    for _ in range(6):
        beta = np.linalg.lstsq(POLY[mask], y[mask], rcond=None)[0]
        r = y - POLY @ beta
        vals = r[mask]
        med = np.median(vals)
        mad = 1.4826 * np.median(np.abs(vals - med)) + 1e-9
        nm = base_mask & (r > med - 3.0 * mad) & (r < med + 2.0 * mad)
        if nm.sum() < 400:
            break
        mask = nm
    return (POLY @ beta).reshape(N, N)

def _outer_clean(Cl, P, sd, tab, pn):
    bg = _robust_bg(Cl)
    D = Cl - bg
    res = D
    snr = correlate(res, P, mode="constant") / (sd * pn + 1e-30)
    pk = (snr == maximum_filter(snr, 3)) & (snr > THR_OUT) & OUTMASK
    jj, ii = np.nonzero(pk)
    if jj.size == 0:
        return D
    order = np.argsort(-snr[jj, ii])
    ox0 = []; oy0 = []
    for q in order:
        a = float(ii[q]); b = float(jj[q])
        if any(np.hypot(a - c, b - e) <= 1.5 for c, e in zip(ox0, oy0)):
            continue
        ox0.append(a); oy0.append(b)
        if len(ox0) >= MAX_OUT:
            break
    if not ox0:
        return D
    ox = np.asarray(ox0, float); oy = np.asarray(oy0, float)
    n = len(ox); noff = 3
    yfit = D[FITM]

    M0, Mx0, My0 = _render(tab, [C0], [C0], FXF, FYF, True)
    M0, Mx0, My0 = M0[:, 0], Mx0[:, 0], My0[:, 0]

    def build_A(xp, yp):
        Mo = _render(tab, xp, yp, FXF, FYF)
        return np.column_stack([M0, Mx0, My0, Mo, PFIT])

    A = build_A(ox, oy)
    beta = np.linalg.lstsq(A, yfit, rcond=None)[0]
    f = beta[noff:noff + n]
    dist = np.hypot(ox - C0, oy - C0)
    cand = np.nonzero((f > 0) & (dist <= RMAX + 0.5))[0]
    if len(cand) > MAX_REF:
        cand = cand[np.argsort(-f[cand])[:MAX_REF]]

    x_init = ox.copy(); y_init = oy.copy()
    if len(cand):
        for _ in range(2):
            r = yfit - A @ beta
            fcur = beta[noff:noff + n]
            _, MxS, MyS = _render(tab, ox[cand], oy[cand], FXF, FYF, True)
            fs = fcur[cand]
            J = np.column_stack([A, MxS * fs[None, :], MyS * fs[None, :]])
            na = A.shape[1]; k = len(cand)
            lam_r = 1e-3 * max(np.abs(J).max(), 1e-9)
            Rg = np.zeros((2 * k, na + 2 * k))
            for q in range(2 * k):
                Rg[q, na + q] = lam_r
            st = np.linalg.lstsq(np.vstack([J, Rg]),
                                 np.concatenate([r, np.zeros(2 * k)]),
                                 rcond=None)[0]
            dxs = np.clip(st[na:na + k], -0.4, 0.4)
            dys = np.clip(st[na + k:na + 2 * k], -0.4, 0.4)
            ox[cand] = np.clip(ox[cand] + dxs, x_init[cand] - 1.0,
                               x_init[cand] + 1.0)
            oy[cand] = np.clip(oy[cand] + dys, y_init[cand] - 1.0,
                               y_init[cand] + 1.0)
            A = build_A(ox, oy)
            beta = np.linalg.lstsq(A, yfit, rcond=None)[0]
    else:
        beta = np.linalg.lstsq(A, yfit, rcond=None)[0]

    f = beta[noff:noff + n]
    keep = f > 0.5 * THR_OUT * sd / pn
    if not np.any(keep):
        return D
    model = (_render(tab, ox[keep], oy[keep], FX, FY) @ f[keep]).reshape(N, N)
    return D - model

def _masked_weights(good, c, K, pbox):
    Km = K[np.ix_(good, good)]
    lam, U = np.linalg.eigh(Km)
    lam = np.maximum(lam, 0.0)
    pm = pbox[good]
    B = np.c_[pm, np.ones(pm.size)]
    CiB = U @ ((U.T @ B) / (1.0 + c * lam)[:, None])
    Q = B.T @ CiB
    return CiB @ np.linalg.solve(Q + 1e-12 * np.eye(2),
                                 np.array([1.0, 0.0]))

def estimate(S, P, sd):
    tab, pn, bw, bq, Ws, PP, K, BXX, BYY, pbox = _prep(P)
    S = np.asarray(S, float)
    sd = float(sd) if np.isfinite(sd) and sd > 0 else 1e-12

    Cl, xs, ys, sol = _clean_inner(S, P, sd, tab, pn, bw, bq)
    Cl = _outer_clean(Cl, P, sd, tab, pn)

    box = Cl[24 - H:25 + H, 24 - H:25 + H].ravel()
    wstat = Ws[JSTAT].reshape(M, M)
    Rs = Cl - (box @ Ws[JREF]) * PP
    o = correlate(Rs, wstat, mode="nearest")[RING]
    med = np.median(o)
    t = 1.4826 * np.median(np.abs(o - med))
    t = t / (sd * np.sqrt((wstat ** 2).sum()) + 1e-30)
    c = float(np.clip(CA * (t ** CB), CG[0], CG[-1]))
    j = int(np.round((np.log(c) - np.log(CG[0])) /
                     (np.log(CG[1]) - np.log(CG[0]))))
    j = int(np.clip(j, 0, len(CG) - 1))
    ans = float(box @ Ws[j])

    good = np.ones(M2, bool)
    nb = 4
    if len(xs) and sol.size >= nb + len(xs):
        f0 = float(sol[0])
        floor = 1.5 * THR_IN * sd / pn
        scale = max(abs(f0), floor)
        fs = np.asarray(sol[nb:nb + len(xs)], float)
        order = np.argsort(-fs)
        for idx in order[:10]:
            fi = float(fs[idx])
            if not np.isfinite(fi) or fi <= 0.20 * scale:
                continue
            xi = float(xs[idx]); yi = float(ys[idx])
            if abs(xi - C0) > H + 1.6 or abs(yi - C0) > H + 1.6:
                continue
            ng = good & (np.hypot(BXX - xi, BYY - yi) > 1.6)
            if ng.sum() >= 55 and ng.sum() < good.sum():
                good = ng

    if not good.all():
        wm = _masked_weights(good, float(CG[j]), K, pbox)
        am = float(box[good] @ wm)
        if np.isfinite(am) and am < 0.90 * ans:
            ans = 0.5 * (ans + am)

    if not np.isfinite(ans) or ans < 0.0:
        ans = 0.0
    return float(ans)
