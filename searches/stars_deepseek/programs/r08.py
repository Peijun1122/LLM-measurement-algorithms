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
PX, PY = Xg[WIN], Yg[WIN]
QX, QY = Xg[DET], Yg[DET]
FX, FY = Xg.ravel(), Yg.ravel()
RR = np.hypot(Xg - C0, Yg - C0)
RING = (RR > 4) & (np.abs(Xg - C0) <= 19) & (np.abs(Yg - C0) <= 19)
BX = Xg[24 - H:25 + H, 24 - H:25 + H].ravel()
BY = Yg[24 - H:25 + H, 24 - H:25 + H].ravel()

_c = {}

def _render(tab, xs, ys, X, Y, deriv=False):
    T, Tx, Ty, c = tab
    L = T.shape[0] - 1
    xs = np.atleast_1d(np.asarray(xs, float))
    ys = np.atleast_1d(np.asarray(ys, float))
    u = (Y[:, None] - ys[None, :] + c) * KS
    v = (X[:, None] - xs[None, :] + c) * KS
    ok = (u >= 0) & (u < L) & (v >= 0) & (v < L)
    u = np.clip(u, 0, L - 1e-6); v = np.clip(v, 0, L - 1e-6)
    i = u.astype(int); j = v.astype(int); a = u - i; b = v - j
    def lk(A):
        return ((A[i, j] * (1 - b) + A[i, j + 1] * b) * (1 - a)
                + (A[i + 1, j] * (1 - b) + A[i + 1, j + 1] * b) * a) * ok
    if deriv:
        return lk(T), -lk(Tx), -lk(Ty)
    return lk(T)

def _shapes(tab, xs, ys, X, Y):
    Mm, Mx, My = _render(tab, xs, ys, X, Y, True)
    rx = X[:, None] - np.atleast_1d(xs)[None, :]
    ry = Y[:, None] - np.atleast_1d(ys)[None, :]
    qd = rx * Mx + ry * My - 2.0 * Mm
    qe1 = rx * Mx - ry * My
    qe2 = ry * Mx + rx * My
    return Mm, qd, qe1, qe2

def _prep(P):
    k = P.tobytes()
    if k in _c:
        return _c[k]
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
    yy, xx = np.mgrid[-H:H + 1, -H:H + 1]
    dy = yy.ravel()[:, None] - yy.ravel()[None, :]
    dx = xx.ravel()[:, None] - xx.ravel()[None, :]
    K = A[c0 + dy.astype(int), c0 + dx.astype(int)] / A[c0, c0]
    lam, U = np.linalg.eigh(K)
    lam = np.maximum(lam, 0.0)

    PP = np.zeros((N, N))
    PP[12:37, 12:37] = P
    ret = (tab, pn, lam, U, PP)
    _c[k] = ret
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
        if any(np.hypot(a - cc, b - ee) <= 1.5 for cc, ee in out):
            continue
        out.append((a, b))
    return out

def _fit(tab, base, d, xs, ys, its):
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    n = len(xs); x0 = xs.copy(); y0 = ys.copy()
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
        R = np.zeros((2 * k2, na + 2 * k2))
        for q in range(2 * k2):
            R[q, na + q] = lam
        st = np.linalg.lstsq(np.r_[J, R], np.r_[r, np.zeros(2 * k2)], rcond=None)[0]
        xs = xs.copy(); ys = ys.copy()
        xs[idx] += np.clip(st[na:na + k2], -0.4, 0.4)
        ys[idx] += np.clip(st[na + k2:na + 2 * k2], -0.4, 0.4)
        xs = np.clip(xs, x0 - 1.0, x0 + 1.0)
        ys = np.clip(ys, y0 - 1.0, y0 + 1.0)
        ddx = xs - C0; ddy = ys - C0
        dd = np.hypot(ddx, ddy) + 1e-9
        sc = np.maximum(1.0, DMIN / dd)
        xs = C0 + ddx * sc; ys = C0 + ddy * sc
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
        Cl = S.copy()
    return Cl, xs, ys, sol

def _refine_shapes(S, tab, sd, pn, xs, ys, sol):
    """Fit small prior-constrained PSF deformations to very bright stars."""
    d = S[WIN]
    nb = 4
    n = len(xs)
    f_init = np.asarray(sol[nb:nb + n], float) if n else np.zeros(0)
    fc = float(sol[0])

    M0 = _render(tab, [C0], [C0], PX, PY)[:, 0]
    A_init_cols = [M0[:, None], np.ones((PX.size, 1)),
                   (PX - C0)[:, None], (PY - C0)[:, None]]
    if n:
        Mn = _render(tab, xs, ys, PX, PY)
        A_init_cols.append(Mn)
    A_init = np.column_stack(A_init_cols)

    shape_cols = []
    rec_neigh = []       # (neighbour index, component)
    rec_central = []
    fac = 12.0 * sd / (pn + 1e-30)
    alpha_prior = 0.06

    if n:
        dist = np.hypot(xs - C0, ys - C0)
        cand = [i for i in range(n)
                if (f_init[i] > fac and dist[i] < 6.0)]
        cand = sorted(cand, key=lambda i: -f_init[i] / (dist[i] + 0.5) ** 2)[:5]
        if cand:
            _, qd, q1, q2 = _shapes(tab, xs[cand], ys[cand], PX, PY)
            for qq, jj in enumerate(cand):
                for arr in (qd, q1, q2):
                    shape_cols.append(f_init[jj] * arr[:, qq])
                    rec_neigh.append((jj, len(rec_neigh) % 3))

    if fc > fac:
        _, qd, q1, q2 = _shapes(tab, [C0], [C0], PX, PY)
        for comp, arr in enumerate((qd, q1, q2)):
            shape_cols.append(fc * arr[:, 0])
            rec_central.append(comp)

    delta_neigh = np.zeros((n, 3))
    delta_c = np.zeros(3)

    if not shape_cols:
        if n:
            Cl = S - (_render(tab, xs, ys, FX, FY) @ f_init).reshape(N, N)
        else:
            Cl = S.copy()
        return Cl, delta_c

    A = np.column_stack([A_init] + [q[:, None] for q in shape_cols])
    ns = len(shape_cols)
    # Prior std 0.06 on each dimensionless deformation, using sky noise.
    R = np.zeros((ns, A.shape[1]))
    for q in range(ns):
        R[q, A.shape[1] - ns + q] = sd / alpha_prior
    solr = np.linalg.lstsq(np.vstack([A, R]),
                           np.concatenate([d, np.zeros(ns)]), rcond=None)[0]

    fc_new = float(solr[0])
    f_new = np.asarray(solr[nb:nb + n], float) if n else np.zeros(0)
    base_shape = nb + n
    ptr = 0
    for jj, comp in rec_neigh:
        delta_neigh[jj, comp] = np.clip(solr[base_shape + ptr], -0.08, 0.08)
        ptr += 1
    for comp in rec_central:
        delta_c[comp] = np.clip(solr[base_shape + ptr], -0.08, 0.08)
        ptr += 1

    if n:
        Mfull = _render(tab, xs, ys, FX, FY)
        model = Mfull @ f_new
        used = np.unique([jj for jj, _ in rec_neigh]).astype(int)
        if used.size:
            _, qd, q1, q2 = _shapes(tab, xs[used], ys[used], FX, FY)
            for jj, comp in rec_neigh:
                pos = int(np.where(used == jj)[0][0])
                arr = (qd, q1, q2)[comp]
                model += (f_init[jj] * delta_neigh[jj, comp]) * arr[:, pos]
        Cl = S - model.reshape(N, N)
    else:
        Cl = S.copy()

    # Convert amplitude-scaled central deformation to relative deformation
    # of the template that will be used by the final GLS filter.
    if fc_new > 0.05 * fc and fc > 0:
        ratio = fc / fc_new
        delta_rel = np.clip(delta_c * ratio, -0.10, 0.10)
    else:
        delta_rel = np.zeros(3)
    return Cl, delta_rel

def estimate(S, P, sd):
    tab, pn, lam, U, PP = _prep(P)
    S = np.asarray(S, float)
    sd = float(sd) if sd > 0 else 1e-12
    one = np.array([C0])

    bw = np.c_[_render(tab, one, one, PX, PY)[:, 0],
               np.ones(PX.size), PX - C0, PY - C0]
    bq = np.c_[_render(tab, one, one, QX, QY)[:, 0],
               np.ones(QX.size), QX - C0, QY - C0]

    Cl, xs, ys, sol = _clean(S, P, sd, tab, pn, bw, bq)
    Cl, drel = _refine_shapes(S, tab, sd, pn, xs, ys, sol)

    # Central profile, including its fitted small deformation.
    Mbox, qd, q1, q2 = _shapes(tab, [C0], [C0], BX, BY)
    pvec = Mbox[:, 0] + drel[0] * qd[:, 0] + drel[1] * q1[:, 0] + drel[2] * q2[:, 0]

    wref = _weights(pvec, CG[JREF], lam, U)
    amp_ref = Cl[24 - H:25 + H, 24 - H:25 + H].ravel() @ wref

    # Full central profile for removing it from the clutter-statistic image.
    Mfull, qdf, q1f, q2f = _shapes(tab, [C0], [C0], FX, FY)
    Pfull = (Mfull[:, 0] + drel[0] * qdf[:, 0]
             + drel[1] * q1f[:, 0] + drel[2] * q2f[:, 0]).reshape(N, N)
    Rs = Cl - amp_ref * Pfull

    # Robust clutter statistic; use the standard cached profile for stability.
    pstd = _render(tab, one, one, BX, BY)[:, 0]
    wstat = _weights(pstd, CG[JSTAT], lam, U).reshape(M, M)
    o = correlate(Rs, wstat, mode="nearest")[RING]
    t = 1.4826 * np.median(np.abs(o - np.median(o)))
    t = t / (sd * np.sqrt((wstat ** 2).sum()) + 1e-30)
    c = float(np.clip(CA * (t ** CB), CG[0], CG[-1]))

    wfinal = _weights(pvec, c, lam, U)
    box = Cl[24 - H:25 + H, 24 - H:25 + H].ravel()
    return float(box @ wfinal)
