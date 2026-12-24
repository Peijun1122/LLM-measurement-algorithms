import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, correlate, maximum_filter
from scipy.signal import correlate2d

N = 48; C0 = 24.0
RW = 7; INNER_SQ = 5.5; INNER_R = 6.0; DMIN = 1.9; THR_IN = 4.0; ROUNDS = 3
KS = 16; H = 5; M = 2 * H + 1; H4 = 4
THR_OUT = 4.8; OUT_R = 5.2; RMAX = 20.0; MAX_OUT = 40; MAX_REF = 14

CG = np.exp(np.linspace(np.log(0.3), np.log(1000), 25))
JREF = 12; JSTAT = 6; CA = 0.6; CB = 1.5

Yg, Xg = np.mgrid[0:N, 0:N].astype(float)
RR = np.hypot(Xg - C0, Yg - C0)
WIN = (np.abs(Xg - C0) <= RW) & (np.abs(Yg - C0) <= RW)
DET = ((np.abs(Xg - C0) <= INNER_SQ) &
       (np.abs(Yg - C0) <= INNER_SQ) & (RR <= INNER_R))
PX, PY = Xg[WIN], Yg[WIN]
QX, QY = Xg[DET], Yg[DET]
FX, FY = Xg.ravel(), Yg.ravel()
RING = (RR > 4.0) & (np.abs(Xg - C0) <= 19.0) & (np.abs(Yg - C0) <= 19.0)

EDGE = (Xg > 1.4) & (Xg < N - 2.4) & (Yg > 1.4) & (Yg < N - 2.4)
OUTMASK = (RR > OUT_R) & (RR <= RMAX) & EDGE

xn = (Xg - C0) / 24.0
yn = (Yg - C0) / 24.0
POLY = np.column_stack([xn.ravel() ** i * yn.ravel() ** j
                        for i in range(4) for j in range(4 - i)])
FITM = (RR > 3.8) & EDGE
FXF, FYF = Xg[FITM], Yg[FITM]
PFIT = POLY[FITM.ravel()]
BGMASK = ((RR > 7.5) & EDGE).ravel()

_cache = {}

def _build_tab(A):
    C = spline_filter(np.pad(A, 3), order=3)
    n = A.shape[0] + 6
    g = np.arange(0, (n - 1) * KS + 1) / KS
    GY, GX = np.meshgrid(g, g, indexing="ij")
    T = map_coordinates(C, [GY, GX], order=3, prefilter=False,
                        mode="constant")
    Ty, Tx = np.gradient(T, 1.0 / KS)
    return (T, Tx, Ty, A.shape[0] // 2 + 3)

def _phase_deblur(P):
    P = np.asarray(P, float)
    m = P.shape[0]
    yy, xx = np.mgrid[0:m, 0:m].astype(float)
    rr = np.hypot(yy - (m // 2), xx - (m // 2))
    taper = np.clip((0.47 * m - rr) / (0.10 * m), 0.0, 1.0)
    taper = 0.5 - 0.5 * np.cos(np.pi * taper)
    Q0 = P * taper
    s = Q0.sum()
    if s > 0:
        Q0 = Q0 / s
    nfft = 64
    Q = np.zeros((nfft, nfft), float)
    st = (nfft - m) // 2
    Q[st:st + m, st:st + m] = Q0
    fx = np.fft.fftfreq(nfft)
    sy = np.sinc(fx)
    den = np.maximum(sy[:, None] * sy[None, :], 0.35)
    R = np.real(np.fft.ifft2(np.fft.fft2(Q) / den))
    Sh = np.maximum(R[st:st + m, st:st + m], 0.0)
    ss = Sh.sum()
    if ss > 0:
        Sh = Sh / ss
    return Sh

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

def _weights_for(P, h, autoc):
    mm = 2 * h + 1
    y, x = np.mgrid[-h:h + 1, -h:h + 1]
    dy = y.ravel()[:, None] - y.ravel()[None, :]
    dx = x.ravel()[:, None] - x.ravel()[None, :]
    c0 = autoc.shape[0] // 2
    K = autoc[c0 + dy.astype(int), c0 + dx.astype(int)] / autoc[c0, c0]
    K = 0.5 * (K + K.T)
    lam, U = np.linalg.eigh(K)
    lam = np.maximum(lam, 0.0)
    pbox = P[12 - h:13 + h, 12 - h:13 + h].ravel()
    B = np.c_[pbox, np.ones(mm * mm)]
    UB = U.T @ B
    e0 = np.array([1.0, 0.0])
    Ws = []
    for cl in CG:
        CiB = U @ (UB / (1.0 + cl * lam)[:, None])
        Qm = B.T @ CiB
        Ws.append(CiB @ np.linalg.solve(Qm + 1e-12 * np.eye(2), e0))
    return np.asarray(Ws)

def _lap_template(P):
    L = np.zeros_like(P)
    L[1:-1, 1:-1] = (P[2:, 1:-1] + P[:-2, 1:-1] +
                     P[1:-1, 2:] + P[1:-1, :-2] -
                     4.0 * P[1:-1, 1:-1])
    L -= L.sum() / L.size
    sc = np.max(np.abs(P)) + 1e-30
    lm = np.max(np.abs(L)) + 1e-30
    return L * (sc / lm)

def _prep(P):
    P = np.asarray(P, float)
    key = P.tobytes()
    if key in _cache:
        return _cache[key]
    if len(_cache) > 4:
        _cache.clear()

    tab = _build_tab(P)
    ltab = _build_tab(_lap_template(P))
    pn = np.sqrt((P ** 2).sum()) + 1e-30

    A = correlate2d(P, P, mode="full")
    Ws = _weights_for(P, H, A)
    Ws4 = _weights_for(P, H4, A)

    Psharp = _phase_deblur(P)
    As = correlate2d(Psharp, Psharp, mode="full")
    Wss = _weights_for(Psharp, H, As)

    PP = np.zeros((N, N))
    PP[12:37, 12:37] = P

    one = np.array([C0])
    bw = np.c_[_render(tab, one, one, PX, PY)[:, 0],
               np.ones(PX.size), PX - C0, PY - C0]
    bq = np.c_[_render(tab, one, one, QX, QY)[:, 0],
               np.ones(QX.size), QX - C0, QY - C0]

    py, px = np.mgrid[-12:13, -12:13].astype(float)
    apmask = np.hypot(py, px) <= 6.0
    apfrac = float(P[apmask].sum()) + 1e-30

    ret = (tab, ltab, pn, bw, bq, Ws, Ws4, Wss, PP, apfrac)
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
        if any(np.hypot(a - c, b - e) <= 1.5 for c, e in out):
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
        rr_in = np.hypot(xs - C0, ys - C0)
        idx = np.nonzero((f > 0) & (rr_in <= 6.6))[0]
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

def _clean_inner(S, P, sd, tab, ltab, pn, bw, bq):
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

    if len(xs) == 0:
        return S.copy(), 0, float(sol[0])

    n = len(xs)
    f = sol[nb:].copy()
    f0 = float(sol[0])

    noise_flux = sd / pn
    dist = np.hypot(xs - C0, ys - C0)
    sel = ((f > max(0.20 * max(f0, 0.0), 10.0 * noise_flux)) &
           (dist <= 8.0) & (f > 0.0))
    cand = np.nonzero(sel)[0]
    ccoef = np.zeros(0)
    if len(cand):
        if len(cand) > 4:
            cand = cand[np.argsort(-f[cand])[:4]]
        sel = np.zeros(n, bool); sel[cand] = True
        MP = _render(tab, xs, ys, PX, PY)
        ML = _render(ltab, xs[sel], ys[sel], PX, PY)
        A = np.c_[bw, MP, ML]
        k = int(sel.sum())
        R = np.zeros((k, A.shape[1]))
        lam = sd / np.maximum(0.07 * np.abs(f[sel]), 1e-30)
        for q in range(k):
            R[q, nb + n + q] = lam[q]
        st = np.linalg.lstsq(np.vstack([A, R]),
                             np.concatenate([d, np.zeros(k)]),
                             rcond=None)[0]
        f = np.maximum(st[nb:nb + n], 0.0)
        ccoef = st[nb + n:].copy()
        ccoef = np.where(f[sel] > 0.0, ccoef, 0.0)
        f0 = float(st[0])

    model_full = _render(tab, xs, ys, FX, FY) @ f
    if len(ccoef):
        model_full = model_full + _render(ltab, xs[sel], ys[sel],
                                          FX, FY) @ ccoef
    Cl = S - model_full.reshape(N, N)

    nsurv = int(np.count_nonzero(f > 0.5 * THR_IN * sd / pn))
    return Cl, nsurv, f0

def _robust_bg_masked(img, base_mask):
    y = img.ravel()
    B = POLY
    mask = base_mask.copy()
    if mask.sum() < 400:
        mask = np.ones(y.size, bool)
    beta = np.zeros(B.shape[1])
    for _ in range(6):
        beta = np.linalg.lstsq(B[mask], y[mask], rcond=None)[0]
        r = y - B @ beta
        vals = r[mask]
        med = np.median(vals)
        mad = 1.4826 * np.median(np.abs(vals - med)) + 1e-9
        nm = base_mask & (r > med - 3.0 * mad) & (r < med + 2.2 * mad)
        if nm.sum() < 400:
            break
        mask = nm
    return (B @ beta).reshape(N, N)

def _outer_clean(Cl, P, sd, tab, ltab, pn, f0, apfrac):
    bg = _robust_bg_masked(Cl, BGMASK)
    C = _render(tab, [C0], [C0], FX, FY)[:, 0].reshape(N, N)
    detres = Cl - f0 * C - bg
    snr = correlate(detres, P, mode="constant") / (sd * pn + 1e-30)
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
    n = len(ox)
    yfit = Cl[FITM]
    M0 = _render(tab, [C0], [C0], FXF, FYF)[:, 0]

    def build_A(xp, yp):
        Mo = _render(tab, xp, yp, FXF, FYF)
        return np.column_stack([M0, Mo, PFIT])

    A = build_A(ox, oy)
    beta = np.linalg.lstsq(A, yfit, rcond=None)[0]
    f = beta[1:1 + n]
    dist = np.hypot(ox - C0, oy - C0)
    cand = np.nonzero((f > 0) & (dist <= 16.0))[0]
    if len(cand) > MAX_REF:
        cand = cand[np.argsort(-f[cand])[:MAX_REF]]

    x_init = ox.copy(); y_init = oy.copy()
    if len(cand):
        for _ in range(2):
            r = yfit - A @ beta
            fcur = beta[1:1 + n]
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

    f = beta[1:1 + n]
    keep = f > 0.5 * THR_OUT * sd / pn
    if not np.any(keep):
        return Cl
    oxk = ox[keep]; oyk = oy[keep]; fk_ref = f[keep].copy()

    def solve_outer(xk, yk, fref):
        nk0 = len(xk)
        dk = np.hypot(xk - C0, yk - C0)
        th = max(0.15 * max(float(beta[0]), 0.0), 15.0 * sd / pn)
        sl = np.nonzero((fref > th) & (dk <= 11.0) & (fref > 0))[0]
        if len(sl) > 4:
            sl = sl[np.argsort(-fref[sl])[:4]]
        Mo_fit = _render(tab, xk, yk, FXF, FYF)
        cols = [M0, Mo_fit]
        ML_fit = None
        if len(sl):
            ML_fit = _render(ltab, xk[sl], yk[sl], FXF, FYF)
            cols.append(ML_fit)
        cols.append(PFIT)
        A2 = np.column_stack(cols)
        if len(sl):
            Rg = np.zeros((len(sl), A2.shape[1]))
            sig = np.maximum(0.07 * np.abs(fref[sl]), 1e-30)
            for q in range(len(sl)):
                Rg[q, 1 + nk0 + q] = sd / sig[q]
            sol2 = np.linalg.lstsq(np.vstack([A2, Rg]),
                                   np.concatenate([yfit, np.zeros(len(sl))]),
                                   rcond=None)[0]
            return (float(sol2[0]), sol2[1:1 + nk0],
                    sol2[1 + nk0:1 + nk0 + len(sl)], sl)
        sol2 = np.linalg.lstsq(A2, yfit, rcond=None)[0]
        return float(sol2[0]), sol2[1:1 + nk0], np.zeros(0), sl

    central_coef, fk, cshape, sel = solve_outer(oxk, oyk, fk_ref)
    good = fk > 0.5 * THR_OUT * sd / pn
    if not good.all():
        oxk = oxk[good]; oyk = oyk[good]; fk_ref = fk[good]
        if len(oxk) == 0:
            return Cl
        central_coef, fk, cshape, sel = solve_outer(oxk, oyk, fk_ref)

    nk = len(oxk)
    Mo_full = _render(tab, oxk, oyk, FX, FY)
    outer_model = (Mo_full @ fk).reshape(N, N)
    ML_full = None
    if len(sel):
        ML_full = _render(ltab, oxk[sel], oyk[sel], FX, FY)
        outer_model = outer_model + (ML_full @ cshape).reshape(N, N)

    distk = np.hypot(oxk - C0, oyk - C0)
    acand = [i for i in range(nk)
             if distk[i] > 11.5 and fk[i] > 12.0 * sd / pn]
    acand = sorted(acand, key=lambda i: -fk[i])[:6]
    cc_ap = central_coef if central_coef > 0 else f0
    for idx in acand:
        xi = float(oxk[idx]); yi = float(oyk[idx])
        fi = float(fk[idx])
        if not np.isfinite(fi) or fi <= 0:
            continue
        other = outer_model - (Mo_full[:, idx] * fi).reshape(N, N)
        resid = Cl - other - cc_ap * C
        dx = Xg - xi; dy = Yg - yi
        dloc = np.hypot(dx, dy)
        am = (dloc > 8.0) & (dloc < 12.0) & EDGE & (RR > 8.0)
        if am.sum() < 60:
            continue
        Bann = np.c_[np.ones(am.sum()), dx[am], dy[am]]
        sann = resid[am]
        mm = np.ones(sann.size, bool)
        bpl = np.zeros(3)
        for _ in range(3):
            if mm.sum() < 25:
                break
            bpl = np.linalg.lstsq(Bann[mm], sann[mm], rcond=None)[0]
            rr0 = sann - Bann @ bpl
            vals = rr0[mm]
            med = np.median(vals)
            mad = 1.4826 * np.median(np.abs(vals - med)) + 1e-9
            nm = np.abs(rr0 - med) < 2.6 * mad
            if nm.sum() < 25:
                break
            mm = nm
        apm = (dloc <= 6.0) & EDGE
        if apm.sum() < 40:
            continue
        Bap = np.c_[np.ones(apm.sum()), dx[apm], dy[apm]]
        raw = np.sum(resid[apm] - Bap @ bpl)
        fap = raw / apfrac
        if not np.isfinite(fap) or fap <= 0:
            continue
        ratio = fap / fi
        if 0.86 <= ratio <= 1.18:
            fk[idx] = fap

    model = (Mo_full @ fk).reshape(N, N)
    if len(sel) and ML_full is not None:
        model = model + (ML_full @ cshape).reshape(N, N)
    return Cl - model

def estimate(S, P, sd):
    tab, ltab, pn, bw, bq, Ws, Ws4, Wss, PP, apfrac = _prep(P)
    S = np.asarray(S, float)
    sd = float(sd) if np.isfinite(sd) and sd > 0 else 1e-12
    Puse = np.asarray(P, float)

    Cl, nsurv, f0 = _clean_inner(S, Puse, sd, tab, ltab, pn, bw, bq)
    Cl = _outer_clean(Cl, Puse, sd, tab, ltab, pn, f0, apfrac)

    box = Cl[24 - H:25 + H, 24 - H:25 + H].ravel()
    Rs = Cl - (box @ Ws[JREF]) * PP
    wstat = Ws[JSTAT].reshape(M, M)
    o = correlate(Rs, wstat, mode="nearest")[RING]
    med = np.median(o)
    t = 1.4826 * np.median(np.abs(o - med))
    t = t / (sd * np.sqrt((wstat ** 2).sum()) + 1e-30)
    c = float(np.clip(CA * (t ** CB), CG[0], CG[-1]))
    j = int(np.round((np.log(c) - np.log(CG[0])) /
                     (np.log(CG[1]) - np.log(CG[0]))))
    j = int(np.clip(j, 0, len(CG) - 1))

    ans = float(box @ Ws[j])

    if nsurv == 0 and c < 0.90:
        b9 = Cl[24 - H4:25 + H4, 24 - H4:25 + H4].ravel()
        p9 = Puse[12 - H4:13 + H4, 12 - H4:13 + H4].ravel()
        ans9 = float(np.linalg.lstsq(np.c_[p9, np.ones(p9.size)], b9,
                                     rcond=None)[0][0])
        if np.isfinite(ans9):
            ans = ans9
    elif c > 3.5:
        sharp = float(box @ Wss[j])
        if np.isfinite(sharp):
            alpha = 0.40 * np.clip((c - 3.5) / 9.0, 0.0, 1.0)
            ans = (1.0 - alpha) * ans + alpha * sharp

    if not np.isfinite(ans) or ans < 0.0:
        ans = 0.0
    return float(ans)
