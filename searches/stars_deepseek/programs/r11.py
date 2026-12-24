import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, correlate, maximum_filter
from scipy.signal import correlate2d

N = 48; C0 = 24.0
RW = 7; INNER_SQ = 6.0; DMIN = 1.9; THR_IN = 4.0; ROUNDS = 3
KS = 16; H = 5; M = 2 * H + 1; M2 = M * M
THR_OUT = 5.0; RMAX = 14.0; MAX_OUT = 32; MAX_REF = 12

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

    # PSF autocorrelation on the 11x11 final box.
    A = correlate2d(P, P, mode="full")
    c0 = A.shape[0] // 2
    yy, xx = np.mgrid[-H:H + 1, -H:H + 1]
    oy = yy.ravel().astype(int); ox = xx.ravel().astype(int)
    dy = oy[:, None] - oy[None, :]
    dx = ox[:, None] - ox[None, :]
    Kbox = A[c0 + dy, c0 + dx] / A[c0, c0]
    Kbox = 0.5 * (Kbox + Kbox.T)

    lam, U = np.linalg.eigh(Kbox)
    lam = np.maximum(lam, 0.0)
    pbox = P[12 - H:13 + H, 12 - H:13 + H].ravel()
    Bstd = np.c_[pbox, np.ones(M2)]
    UB = U.T @ Bstd
    Ws = []
    e0 = np.array([1.0, 0.0])
    for cl in CG:
        CiB = U @ (UB / (1.0 + cl * lam)[:, None])
        Q = Bstd.T @ CiB
        Ws.append(CiB @ np.linalg.solve(Q + 1e-12 * np.eye(2), e0))
    Ws = np.asarray(Ws)

    # Opposite-pair decomposition of the 11x11 box.
    pairs = []
    for iy in range(M):
        for ix in range(M):
            ddy = iy - H; ddx = ix - H
            if ddy == 0 and ddx == 0:
                continue
            if ddx > 0 or (ddx == 0 and ddy > 0):
                pairs.append((ddx, ddy))
    npair = len(pairs)
    pair_ip = np.zeros(npair, int); pair_im = np.zeros(npair, int)
    Mop = np.zeros((npair + 1, M2))
    for k, (ddx, ddy) in enumerate(pairs):
        ip = (H + ddy) * M + (H + ddx)
        im = (H - ddy) * M + (H - ddx)
        pair_ip[k] = ip; pair_im[k] = im
        Mop[k, ip] = 0.5; Mop[k, im] = 0.5
    center_idx = H * M + H
    Mop[npair, center_idx] = 1.0
    D0 = np.r_[np.full(npair, 0.5), 1.0]
    Kpair = Mop @ Kbox @ Mop.T

    GyP, GxP = np.gradient(P)
    pplus = np.zeros(npair); pminus = np.zeros(npair)
    Dpairs = np.zeros((npair, 4))
    for k, (ddx, ddy) in enumerate(pairs):
        p1 = P[12 + ddy, 12 + ddx]
        p2 = P[12 - ddy, 12 - ddx]
        pplus[k] = p1; pminus[k] = p2
        # d = (plus - minus)/2; antisymmetric columns for offset and gradient
        Dpairs[k, 0] = -GxP[12 + ddy, 12 + ddx]
        Dpairs[k, 1] = -GyP[12 + ddy, 12 + ddx]
        Dpairs[k, 2] = ddx
        Dpairs[k, 3] = ddy
    pvec_pair = np.r_[0.5 * (pplus + pminus), P[12, 12]]
    pasym = 0.5 * (pplus - pminus)
    pamp_pair = np.maximum(np.abs(pplus), np.abs(pminus))

    PP = np.zeros((N, N))
    PP[12:37, 12:37] = P

    ret = (tab, pn, Ws, PP, Kpair, pvec_pair, pasym,
           Dpairs, D0, pair_ip, pair_im, center_idx, pamp_pair)
    _cache[key] = ret
    return ret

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

def _fit_inner(tab, base, d, xs, ys, its):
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
        idx = np.nonzero((f > 0) & (np.abs(xs - C0) <= RW) &
                         (np.abs(ys - C0) <= RW))[0]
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
        xs = C0 + ddx * sc; ys = C0 + ddy * sc
    return xs, ys, sol

def _clean_inner(S, P, sd, tab, pn, bw, bq):
    d = S[WIN]
    xs = np.zeros(0); ys = np.zeros(0)
    nb = bw.shape[1]
    sol = np.zeros(nb)
    for rnd in range(ROUNDS + 1):
        xs, ys, sol = _fit_inner(tab, bw, d, xs, ys, 4 if len(xs) else 0)
        if len(xs):
            keep = sol[nb:] > 0.5 * THR_IN * sd / pn
            if not keep.all():
                xs, ys = xs[keep], ys[keep]
                xs, ys, sol = _fit_inner(tab, bw, d, xs, ys, 0)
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
    return Cl

def _robust_bg(img):
    y = img.ravel()
    B = POLY
    mask = np.ones(y.size, bool)
    beta = np.zeros(B.shape[1])
    for _ in range(5):
        beta = np.linalg.lstsq(B[mask], y[mask], rcond=None)[0]
        r = y - B @ beta
        med = np.median(r)
        mad = 1.4826 * np.median(np.abs(r - med)) + 1e-9
        nm = (r > med - 3.0 * mad) & (r < med + 2.0 * mad)
        if nm.sum() < 300:
            break
        mask = nm
    return (B @ beta).reshape(N, N)

def _outer_clean(Cl, P, sd, tab, pn):
    bg = _robust_bg(Cl)
    res = Cl - bg
    snr = correlate(res, P, mode="constant") / (sd * pn + 1e-30)
    pk = (snr == maximum_filter(snr, 3)) & (snr > THR_OUT) & OUTMASK
    jj, ii = np.nonzero(pk)
    if jj.size == 0:
        return Cl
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
        return Cl
    ox = np.asarray(ox0, float); oy = np.asarray(oy0, float)
    n = len(ox); noff = 3
    yfit = Cl[FITM]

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
        return Cl
    model = (_render(tab, ox[keep], oy[keep], FX, FY) @ f[keep]).reshape(N, N)
    return Cl - model

def estimate(S, P, sd):
    (tab, pn, Ws, PP, Kpair, pvec_pair, pasym, Dpairs,
     D0, pair_ip, pair_im, center_idx, pamp_pair) = _prep(P)
    S = np.asarray(S, float)
    sd = float(sd) if np.isfinite(sd) and sd > 0 else 1e-12
    one = np.array([C0])

    bw = np.c_[_render(tab, one, one, PX, PY)[:, 0],
               np.ones(PX.size), PX - C0, PY - C0]
    bq = np.c_[_render(tab, one, one, QX, QY)[:, 0],
               np.ones(QX.size), QX - C0, QY - C0]

    Cl = _clean_inner(S, P, sd, tab, pn, bw, bq)
    Cl = _outer_clean(Cl, P, sd, tab, pn)

    box = Cl[24 - H:25 + H, 24 - H:25 + H].ravel()

    # Adaptive unresolved-star clutter scale from the standard symmetric filter.
    Rs = Cl - (box @ Ws[JREF]) * PP
    wstat = Ws[JSTAT].reshape(M, M)
    o = correlate(Rs, wstat, mode="nearest")[RING]
    t = 1.4826 * np.median(np.abs(o - np.median(o)))
    t = t / (sd * np.sqrt((wstat ** 2).sum()) + 1e-30)
    c = float(np.clip(CA * (t ** CB), CG[0], CG[-1]))

    # Opposite-pair means and differences.
    s_pair = 0.5 * (box[pair_ip] + box[pair_im])
    d_pair = 0.5 * (box[pair_ip] - box[pair_im])
    s_vec = np.r_[s_pair, box[center_idx]]
    B = np.c_[pvec_pair, np.ones(M2 // 2 + 1)]

    # Rough central amplitude and remove the template's own odd part.
    C0mat = np.diag(D0) + c * Kpair
    C0mat = C0mat + 1e-9 * max(np.abs(np.diag(C0mat)).max(), 1.0) * np.eye(C0mat.shape[0])
    CiB = np.linalg.solve(C0mat, B)
    Qm = B.T @ CiB
    e0 = np.array([1.0, 0.0])
    w0 = CiB @ np.linalg.solve(Qm + 1e-12 * np.eye(2), e0)
    f_rough = float(s_vec @ w0)

    d_use = d_pair - f_rough * pasym
    npr = d_pair.size
    wr = np.ones(npr)
    beta = np.zeros(4)
    f_floor = max(abs(f_rough), 0.0)
    for it in range(6):
        sw = np.sqrt(np.maximum(wr, 1e-6))
        Aw = Dpairs * sw[:, None]
        yw = d_use * sw
        beta = np.linalg.lstsq(Aw, yw, rcond=None)[0]
        r = d_use - Dpairs @ beta
        med = np.median(r)
        mad = 1.4826 * np.median(np.abs(r - med))
        sc = max(float(mad), 0.55 * sd)
        sig = np.sqrt(sc * sc + (0.015 * f_floor * pamp_pair) ** 2)
        wr = np.minimum(1.0, 1.5 * sig / (np.abs(r) + 1e-12))

    q = d_use - Dpairs @ beta
    medq = np.median(q)
    madq = 1.4826 * np.median(np.abs(q - medq))
    tau = max(float(madq), 0.55 * sd)
    tau = min(tau, 2.5 * sd)
    sigk = np.sqrt(tau * tau + (0.015 * f_floor * pamp_pair) ** 2)
    u = np.abs(q) / (3.0 * sigk + 1e-30)
    w_asym = 1.0 / (1.0 + u ** 4)
    w_asym = np.clip(w_asym, 0.02, 1.0)

    extra = np.zeros(M2 // 2 + 1)
    extra[:npr] = D0[:npr] * (1.0 / w_asym - 1.0)

    Cmat = np.diag(D0 + extra) + c * Kpair
    Cmat = Cmat + 1e-9 * max(np.abs(np.diag(Cmat)).max(), 1.0) * np.eye(Cmat.shape[0])
    CiB = np.linalg.solve(Cmat, B)
    Qm = B.T @ CiB
    wf = CiB @ np.linalg.solve(Qm + 1e-12 * np.eye(2), e0)
    ans = float(s_vec @ wf)
    if not np.isfinite(ans) or ans < 0.0:
        ans = 0.0
    return ans
