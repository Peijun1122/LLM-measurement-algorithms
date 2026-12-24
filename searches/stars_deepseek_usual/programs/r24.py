"""Sparse PSF forward model with regularised moving centre, central and neighbour
Hermite shape modes, clut ter-aware neighbour detection including very close
high-significance companions, outer-annulus glow refit and a robust local
profile measurement."""
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, correlate, maximum_filter

N = 48; C0 = 24.0; K = 16
RW = 20.0; DETR = 19.0; THR = 4.7; THR_CLOSE = 6.2; THR_VCLOSE = 8.5
THR_VVCLOSE = 14.0
MINC = 0.85; MINC_CLOSE = 0.58; CLOSE_FLUX_SNR = 18.0
SEP = 1.10; MAXSTARS = 36; ADD_MAX = 12; ROUNDS = 3
ALPHA = 0.05; ALPHA_DET = 0.030; ROB = 2.5; KEEP_SNR = 2.0
SHAPE_MAX = 8; SHAPE_SNR = 7.0; SHAPE_FRAC = 0.026; SHAPE_CEN_FRAC = 0.032
LOCAL_SHAPE_FRAC = 0.025
CEN_PRIOR_MIN = 0.26; CEN_PRIOR_MAX = 0.60; BG_RAD = 13.0; BG_ORDER = 3

Yg, Xg = np.mgrid[0:N, 0:N].astype(float)
FX, FY = Xg.ravel(), Yg.ravel()
RR = np.hypot(Xg - C0, Yg - C0)
REG = (np.abs(Xg - C0) <= RW) & (np.abs(Yg - C0) <= RW)
RX, RY = Xg[REG], Yg[REG]


def _dct_raw(X, Y, order=4):
    x = (X + 0.5) / N; y = (Y + 0.5) / N
    cols = []
    for m in range(order + 1):
        for n in range(order + 1 - m):
            cols.append(np.cos(np.pi * m * x) * np.cos(np.pi * n * y))
    return np.stack(cols, axis=1)


_raw_reg = _dct_raw(RX, RY, 4)
_raw_full = _dct_raw(FX, FY, 4)
_bn = np.sqrt((_raw_reg ** 2).sum(axis=0))
BREG = _raw_reg / _bn[None, :]
BFULL = _raw_full / _bn[None, :]

BFBG_raw_full = _dct_raw(FX, FY, BG_ORDER)
_bfn = np.sqrt((BFBG_raw_full ** 2).sum(axis=0))
BFBG = BFBG_raw_full / _bfn[None, :]

_c = {}


def _rob_weight(z, c=4.0):
    z = np.asarray(z, float)
    u = z / c
    w = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
    if np.count_nonzero(w > 0.0) < 0.25 * w.size:
        w = 1.0 / (1.0 + (z / 2.8) ** 2)
    return w


def _prep(P):
    key = P.tobytes()
    if key not in _c:
        if len(_c) > 4:
            _c.clear()
        P = np.asarray(P, float)
        C = spline_filter(np.pad(P, 3), order=3)
        n = P.shape[0] + 6
        g = np.arange(0, (n - 1) * K + 1) / K
        GY, GX = np.meshgrid(g, g, indexing="ij")
        T = map_coordinates(C, [GY, GX], order=3, prefilter=False, mode="constant")
        Ty, Tx = np.gradient(T, 1.0 / K)
        yy, xx = np.mgrid[-12:13, -12:13].astype(float)
        ww = P / max(P.sum(), 1e-30)
        S2 = float(np.clip(0.5 * ((ww * xx * xx).sum() + (ww * yy * yy).sum()), 1.0, 5.0))
        Txx = S2 * np.gradient(Tx, 1.0 / K, axis=1)
        Txy = S2 * np.gradient(Tx, 1.0 / K, axis=0)
        Tyy = S2 * np.gradient(Ty, 1.0 / K, axis=0)
        tab = (T, Tx, Ty, Txx, Txy, Tyy, P.shape[0] // 2 + 3)
        pn = float(np.sqrt((P ** 2).sum()))
        _c[key] = (tab, pn, P)
    return _c[key]


def _render(tab, xs, ys, X, Y, deriv=False):
    T, Tx, Ty, Txx, Txy, Tyy, c = tab
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    if xs.size == 0:
        z = np.zeros((X.size, 0))
        return (z, z, z) if deriv else z
    L = T.shape[0] - 1
    u = (Y[:, None] - ys[None, :] + c) * K
    v = (X[:, None] - xs[None, :] + c) * K
    ok = (u >= 0) & (u < L) & (v >= 0) & (v < L)
    u = np.clip(u, 0, L - 1e-6); v = np.clip(v, 0, L - 1e-6)
    i = u.astype(int); j = v.astype(int)
    a = u - i; b = v - j

    def lk(A):
        return ((A[i, j] * (1 - b) + A[i, j + 1] * b) * (1 - a) +
                (A[i + 1, j] * (1 - b) + A[i + 1, j + 1] * b) * a) * ok

    if deriv:
        return lk(T), -lk(Tx), -lk(Ty)
    return lk(T)


def _render_shapes(tab, xs, ys, X, Y):
    T, Tx, Ty, Txx, Txy, Tyy, c = tab
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    if xs.size == 0:
        z = np.zeros((X.size, 0))
        return z, z, z
    L = T.shape[0] - 1
    u = (Y[:, None] - ys[None, :] + c) * K
    v = (X[:, None] - xs[None, :] + c) * K
    ok = (u >= 0) & (u < L) & (v >= 0) & (v < L)
    u = np.clip(u, 0, L - 1e-6); v = np.clip(v, 0, L - 1e-6)
    i = u.astype(int); j = v.astype(int)
    a = u - i; b = v - j

    def lk(A):
        return ((A[i, j] * (1 - b) + A[i, j + 1] * b) * (1 - a) +
                (A[i + 1, j] * (1 - b) + A[i + 1, j + 1] * b) * a) * ok

    return lk(Txx), lk(Txy), lk(Tyy)


def _solve_sym(G, b):
    m = G.shape[0]
    if m == 0:
        return np.zeros(0)
    sc = max(float(np.trace(G)) / m, 1e-30)
    G = G + (1e-10 * sc) * np.eye(m)
    try:
        return np.linalg.solve(G, b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(G, b, rcond=None)[0]


def _wls(A, d, w):
    Aw = A * w[:, None]
    return _solve_sym(Aw.T @ Aw, Aw.T @ (d * w))


def _solve_nonneg(A, d, w, nstar):
    Aw = A * w[:, None]
    dw = d * w
    G = Aw.T @ Aw
    b = Aw.T @ dw
    m = A.shape[1]
    active = np.ones(m, bool)
    vals = np.zeros(m)
    for _ in range(nstar + 2):
        cols = np.nonzero(active)[0]
        if cols.size == 0:
            break
        s = _solve_sym(G[np.ix_(cols, cols)], b[cols])
        vals[:] = 0.0; vals[cols] = s
        neg = active[:nstar] & (vals[:nstar] < -1e-9)
        if not neg.any():
            break
        idx = np.nonzero(neg)[0]
        active[idx[np.argmin(vals[idx])]] = False
    return vals


def _fit(S, sd, tab, pn, cx, cy, xs, ys, x0, y0, refine=0):
    d = S[REG]; nstar = 1 + len(xs)
    fnoise = sd / max(pn, 1e-12)

    def build(cxv, cyv, xv, yv):
        Mc = _render(tab, [cxv], [cyv], RX, RY)[:, 0]
        if len(xv):
            return np.c_[Mc[:, None], _render(tab, xv, yv, RX, RY), BREG]
        return np.c_[Mc[:, None], BREG]

    A = build(cx, cy, xs, ys)
    w = np.ones(d.size) / max(sd, 1e-12)
    sol = _solve_nonneg(A, d, w, nstar)
    for _ in range(2):
        model = A @ sol
        var = sd ** 2 + (ALPHA * np.maximum(model, 0.0)) ** 2
        z = np.abs(d - model) / np.sqrt(np.maximum(var, 1e-30))
        rob = 1.0 / (1.0 + (z / ROB) ** 2)
        w = np.sqrt(rob / np.maximum(var, 1e-30))
        sol = _solve_nonneg(A, d, w, nstar)

    nref = int(refine)
    for _r in range(nref):
        f = sol[:nstar]
        pos = np.nonzero(f[1:] > 1e-9)[0]
        _, Mcx, Mcy = _render(tab, [cx], [cy], RX, RY, deriv=True)
        Cdx = Mcx[:, 0] * f[0]; Cdy = Mcy[:, 0] * f[0]
        if pos.size:
            _, Mx, My = _render(tab, xs, ys, RX, RY, deriv=True)
            Dx = Mx[:, pos] * f[1 + pos][None, :]
            Dy = My[:, pos] * f[1 + pos][None, :]
        else:
            Dx = np.zeros((d.size, 0)); Dy = np.zeros((d.size, 0))
        J = np.c_[A, Cdx[:, None], Cdy[:, None], Dx, Dy]
        nb = A.shape[1]; k = pos.size
        r = d - A @ sol
        Jw = J * w[:, None]
        G = Jw.T @ Jw
        rhs = Jw.T @ (r * w)

        denom = max(abs(float(f[0])), 5.0 * fnoise, 1e-30)
        pull = 0.0
        for q in range(len(xs)):
            dd = np.hypot(xs[q] - cx, ys[q] - cy)
            if dd < 10.0:
                pull += (max(float(f[1 + q]), 0.0) / denom) * np.exp(-dd / 4.0)
        cen_prior = float(np.clip(CEN_PRIOR_MIN + 0.45 * min(pull, 1.0),
                                  CEN_PRIOR_MIN, CEN_PRIOR_MAX))
        wc2 = 1.0 / (cen_prior * cen_prior)
        G[nb, nb] += wc2
        G[nb + 1, nb + 1] += wc2
        rhs[nb] += (C0 - cx) * wc2
        rhs[nb + 1] += (C0 - cy) * wc2
        if k:
            lam = 1e-3 * (np.abs(Jw).max() + 1e-12)
            di = lam * lam
            for t in range(2 * k):
                G[nb + 2 + t, nb + 2 + t] += di + 1e-30
        st = _solve_sym(G, rhs)

        dcx = float(np.clip(st[nb], -0.35, 0.35))
        dcy = float(np.clip(st[nb + 1], -0.35, 0.35))
        cx = float(np.clip(cx + dcx, C0 - 1.0, C0 + 1.0))
        cy = float(np.clip(cy + dcy, C0 - 1.0, C0 + 1.0))
        if k:
            xs = xs.copy(); ys = ys.copy()
            xs[pos] += np.clip(st[nb + 2:nb + 2 + k], -0.35, 0.35)
            ys[pos] += np.clip(st[nb + 2 + k:nb + 2 + 2 * k], -0.35, 0.35)
            xs = np.clip(xs, x0 - 1.5, x0 + 1.5)
            ys = np.clip(ys, y0 - 1.5, y0 + 1.5)

            def floor_for(q):
                fq = f[1 + q] if (1 + q) < f.size else 0.0
                return MINC_CLOSE if abs(float(fq)) > CLOSE_FLUX_SNR * fnoise else MINC

            for q in range(len(xs)):
                mn = floor_for(q)
                dxc = xs[q] - cx; dyc = ys[q] - cy
                dd = np.hypot(dxc, dyc) + 1e-9
                if dd < mn:
                    sc = mn / dd
                    xs[q] = cx + dxc * sc; ys[q] = cy + dyc * sc
            if len(xs) > 1:
                for _ in range(2):
                    for a in range(len(xs)):
                        for b in range(a + 1, len(xs)):
                            vx = xs[b] - xs[a]; vy = ys[b] - ys[a]
                            dd = np.hypot(vx, vy) + 1e-9
                            if dd < 1.0:
                                sh = 0.5 * (1.0 - dd)
                                xs[a] -= sh * vx / dd; xs[b] += sh * vx / dd
                                ys[a] -= sh * vy / dd; ys[b] += sh * vy / dd
                    for q in range(len(xs)):
                        mn = floor_for(q)
                        dxc = xs[q] - cx; dyc = ys[q] - cy
                        dd = np.hypot(dxc, dyc) + 1e-9
                        if dd < mn:
                            sc = mn / dd
                            xs[q] = cx + dxc * sc; ys[q] = cy + dyc * sc
        A = build(cx, cy, xs, ys)
        sol = _solve_nonneg(A, d, w, 1 + len(xs))

    sh_idx = np.zeros(0, dtype=int)
    f = sol[:1 + len(xs)]
    cand = []
    for q in range(len(xs)):
        dist = np.hypot(xs[q] - cx, ys[q] - cy)
        fq = f[1 + q]
        if dist < 16.0 and fq > SHAPE_SNR * fnoise:
            cand.append((fq / (1.0 + (dist / 8.0) ** 2), q))
    cand.sort(reverse=True)
    if cand:
        sh_idx = np.array([q for _, q in cand[:SHAPE_MAX]], dtype=int)
    ns = len(sh_idx)
    nstar2 = 1 + len(xs)
    nsh = 3 + 3 * ns
    Mxx_c, Mxy_c, Myy_c = _render_shapes(tab, [cx], [cy], RX, RY)
    SC = np.empty((d.size, nsh))
    SC[:, 0] = Mxx_c[:, 0]; SC[:, 1] = Mxy_c[:, 0]; SC[:, 2] = Myy_c[:, 0]
    if ns:
        Mxx, Mxy, Myy = _render_shapes(tab, xs[sh_idx], ys[sh_idx], RX, RY)
        for t in range(ns):
            SC[:, 3 + 3 * t] = Mxx[:, t]
            SC[:, 4 + 3 * t] = Mxy[:, t]
            SC[:, 5 + 3 * t] = Myy[:, t]
    Araw = np.c_[A[:, :nstar2], SC, A[:, nstar2:]]
    ntot = Araw.shape[1]
    Prows = np.zeros((nsh, ntot))
    Prows[np.arange(nsh), nstar2 + np.arange(nsh)] = 1.0
    A_aug = np.r_[Araw, Prows]
    d_aug = np.r_[d, np.zeros(nsh)]
    std_sh = np.empty(nsh)
    std_sh[:3] = SHAPE_CEN_FRAC * max(abs(float(f[0])), fnoise)
    for t, q in enumerate(sh_idx):
        std_sh[3 + 3 * t:6 + 3 * t] = SHAPE_FRAC * max(abs(float(f[1 + q])), fnoise)
    prior_w = 1.0 / np.maximum(std_sh, 1e-30)
    sol = _solve_nonneg(A_aug, d_aug, np.r_[w, prior_w], nstar2)
    for _ in range(2):
        model = Araw @ sol
        var = sd ** 2 + (ALPHA * np.maximum(model, 0.0)) ** 2
        z = np.abs(d - model) / np.sqrt(np.maximum(var, 1e-30))
        rob = 1.0 / (1.0 + (z / ROB) ** 2)
        wd = np.sqrt(rob / np.maximum(var, 1e-30))
        sol = _solve_nonneg(A_aug, d_aug, np.r_[wd, prior_w], nstar2)

    return cx, cy, xs, ys, sol, A, sh_idx


def _model(tab, cx, cy, xs, ys, sol, sh_idx, X, Y, B, central=True):
    nstar = 1 + len(xs)
    ns = len(sh_idx)
    nsh = 3 + 3 * ns
    m = np.zeros(X.size)
    if central:
        m += _render(tab, [cx], [cy], X, Y)[:, 0] * sol[0]
        Mxx_c, Mxy_c, Myy_c = _render_shapes(tab, [cx], [cy], X, Y)
        m += (Mxx_c[:, 0] * sol[nstar] + Mxy_c[:, 0] * sol[nstar + 1] +
              Myy_c[:, 0] * sol[nstar + 2])
    if len(xs):
        m += _render(tab, xs, ys, X, Y) @ sol[1:nstar]
    if ns:
        Mxx, Mxy, Myy = _render_shapes(tab, xs[sh_idx], ys[sh_idx], X, Y)
        coef = sol[nstar + 3:nstar + 3 + 3 * ns].reshape(ns, 3)
        m += Mxx @ coef[:, 0] + Mxy @ coef[:, 1] + Myy @ coef[:, 2]
    if B is not None and B.shape[1] > 0:
        m += B @ sol[nstar + nsh:]
    return m


def _neighbours_full(tab, xs, ys, sol, sh_idx, X, Y):
    nstar = 1 + len(xs)
    ns = len(sh_idx)
    m = np.zeros(X.size)
    if len(xs):
        m += _render(tab, xs, ys, X, Y) @ sol[1:nstar]
    if ns:
        Mxx, Mxy, Myy = _render_shapes(tab, xs[sh_idx], ys[sh_idx], X, Y)
        coef = sol[nstar + 3:nstar + 3 + 3 * ns].reshape(ns, 3)
        m += Mxx @ coef[:, 0] + Mxy @ coef[:, 1] + Myy @ coef[:, 2]
    return m


def _residual_full(S, tab, cx, cy, xs, ys, sol, sh_idx):
    mod = _model(tab, cx, cy, xs, ys, sol, sh_idx, FX, FY, BFULL, True).reshape(N, N)
    return S - mod, mod


def _local_fit(T, sd, tab, cx, cy, fnoise):
    H = 5
    yy, xx = np.mgrid[24 - H:25 + H, 24 - H:25 + H].astype(float)
    X = xx.ravel(); Y = yy.ravel()
    d = T[24 - H:25 + H, 24 - H:25 + H].ravel()
    P0, Px, Py = _render(tab, [cx], [cy], X, Y, deriv=True)
    Mxx, Mxy, Myy = _render_shapes(tab, [cx], [cy], X, Y)
    u = (X - C0) / 5.0; v = (Y - C0) / 5.0
    A0 = np.c_[P0[:, 0], Px[:, 0], Py[:, 0], np.ones(X.size), u, v]
    w0 = np.ones(d.size) / max(sd, 1e-12)
    sol0 = _wls(A0, d, w0)
    fscale = max(abs(float(sol0[0])), fnoise)
    Araw = np.c_[P0[:, 0], Px[:, 0], Py[:, 0],
                 Mxx[:, 0], Mxy[:, 0], Myy[:, 0],
                 np.ones(X.size), u, v]
    Ap = np.zeros((3, 9))
    Ap[0, 3] = Ap[1, 4] = Ap[2, 5] = 1.0
    stdsh = max(LOCAL_SHAPE_FRAC * fscale, 1e-30)
    wp = np.full(3, 1.0 / stdsh)
    w = np.ones(d.size) / max(sd, 1e-12)
    sol = sol0
    for _ in range(5):
        Aaug = np.r_[Araw, Ap]
        waug = np.r_[w, wp]
        sol = _wls(Aaug, np.r_[d, np.zeros(3)], waug)
        mod = Araw @ sol
        var = sd ** 2 + (ALPHA * np.maximum(mod, 0.0)) ** 2
        z = np.abs(d - mod) / np.sqrt(np.maximum(var, 1e-30))
        rob = _rob_weight(z, 4.0)
        w = np.sqrt(rob / np.maximum(var, 1e-30))
    return float(sol[0])


def _refit_background(Sf, sd, neigh, mask):
    d = Sf[mask] - neigh[mask]
    A = BFBG[mask]
    var0 = sd ** 2 + (ALPHA * np.maximum(neigh[mask], 0.0)) ** 2
    w = 1.0 / np.sqrt(np.maximum(var0, 1e-30))
    b = _wls(A, d, w)
    for _ in range(3):
        mb = A @ b
        total = np.maximum(neigh[mask] + mb, 0.0)
        var = sd ** 2 + (ALPHA * total) ** 2
        sig = np.sqrt(np.maximum(var, 1e-30))
        rr = (d - mb) / sig
        med = np.median(rr)
        mad = 1.4826 * np.median(np.abs(rr - med))
        scale = max(1.0, float(mad))
        z = np.abs(rr - med) / scale
        rob = _rob_weight(z, 4.0)
        w = np.sqrt(rob) / sig
        b = _wls(A, d, w)
    return b


def estimate(S, P, sd):
    P = np.asarray(P, float)
    tab, pn, _ = _prep(P)
    S = np.asarray(S, float)
    Sf = S.ravel()
    sd = max(float(sd), 1e-12)
    fnoise = sd / max(pn, 1e-12)
    base_var = (sd * pn) ** 2
    P2 = P * P

    cx, cy = C0, C0
    xs = np.zeros(0); ys = np.zeros(0); x0 = np.zeros(0); y0 = np.zeros(0)
    cx, cy, xs, ys, sol, A, sh_idx = _fit(
        S, sd, tab, pn, cx, cy, xs, ys, x0, y0, refine=0)

    for rnd in range(ROUNDS):
        res, mod = _residual_full(S, tab, cx, cy, xs, ys, sol, sh_idx)
        num = correlate(res, P, mode="constant")
        vmod = ALPHA_DET * np.maximum(mod, 0.0)
        cl = correlate(vmod * vmod, P2, mode="constant")
        den = np.sqrt(np.maximum(base_var + cl, base_var))
        snr = num / den
        pk = (snr == maximum_filter(snr, 3)) & (snr > THR) & (RR <= DETR)
        jj, ii = np.nonzero(pk)
        order = np.argsort(-snr[jj, ii])
        cand = []
        for q in order:
            a = float(ii[q]); b_ = float(jj[q]); s = float(snr[jj[q], ii[q]])
            if a < 2 or a > 45 or b_ < 2 or b_ > 45:
                continue
            dc = np.hypot(a - cx, b_ - cy)
            if dc < 0.42:
                continue
            if dc < MINC:
                if s < THR_VVCLOSE:
                    continue
            elif dc < 1.5:
                if s < THR_VCLOSE:
                    continue
            elif dc < 2.2:
                if s < THR_CLOSE:
                    continue
            if len(xs) and np.any(np.hypot(xs - a, ys - b_) < SEP):
                continue
            if any(np.hypot(a - u, b_ - v) < SEP for u, v in cand):
                continue
            cand.append((a, b_))
            if len(cand) >= ADD_MAX:
                break
        room = MAXSTARS - len(xs)
        if not cand or room <= 0:
            break
        cand = cand[:room]
        nx = np.array([u for u, v in cand]); ny = np.array([v for u, v in cand])
        xs = np.r_[xs, nx]; ys = np.r_[ys, ny]
        x0 = np.r_[x0, nx]; y0 = np.r_[y0, ny]
        nref = 2 if rnd == ROUNDS - 1 else 1
        cx, cy, xs, ys, sol, A, sh_idx = _fit(
            S, sd, tab, pn, cx, cy, xs, ys, x0, y0, refine=nref)
        if len(xs):
            f = sol[1:1 + len(xs)]
            keep = f > KEEP_SNR * fnoise
            if not keep.all():
                xs = xs[keep]; ys = ys[keep]; x0 = x0[keep]; y0 = y0[keep]
                cx, cy, xs, ys, sol, A, sh_idx = _fit(
                    S, sd, tab, pn, cx, cy, xs, ys, x0, y0, refine=0)

    if len(xs):
        f = sol[1:1 + len(xs)]
        keep = f > KEEP_SNR * fnoise
        if not keep.all():
            xs = xs[keep]; ys = ys[keep]; x0 = x0[keep]; y0 = y0[keep]
            cx, cy, xs, ys, sol, A, sh_idx = _fit(
                S, sd, tab, pn, cx, cy, xs, ys, x0, y0, refine=2)

    neigh = _neighbours_full(tab, xs, ys, sol, sh_idx, FX, FY)
    nstar = 1 + len(xs)
    nsh = 3 * (1 + len(sh_idx))
    bg_old = BFULL @ sol[nstar + nsh:]
    T0 = (Sf - neigh - bg_old).reshape(N, N)
    val0 = max(float(_local_fit(T0, sd, tab, cx, cy, fnoise)), 0.0)

    m2 = REG & (np.hypot(Xg - cx, Yg - cy) > BG_RAD)
    mask = m2.ravel()
    if mask.sum() < 150:
        return val0

    try:
        bnew = _refit_background(Sf, sd, neigh, mask)
        if not np.all(np.isfinite(bnew)):
            return val0
        bg_new = BFBG @ bnew
        if not np.all(np.isfinite(bg_new)):
            return val0
        T1 = (Sf - neigh - bg_new).reshape(N, N)
        val = float(_local_fit(T1, sd, tab, cx, cy, fnoise))
        if not np.isfinite(val):
            return val0
        return max(val, 0.0)
    except Exception:
        return val0
