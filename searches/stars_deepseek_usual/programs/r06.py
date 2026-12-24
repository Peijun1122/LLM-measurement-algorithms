"""Global DCT glow + sparse neighbour subtraction, then joint local re-deblending of the centre and nearby neighbours, then local robust profile measurement."""
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, correlate, maximum_filter

N = 48; C0 = 24.0; K = 12
RW = 20.0; DETR = 18.0; THR = 4.7; THR_CLOSE = 6.2
MINC = 1.15; SEP = 1.4; MAXSTARS = 28; ADD_MAX = 8; ROUNDS = 3
ALPHA = 0.05; ROB = 2.5; KEEP_SNR = 2.0
SHAPE_MAX = 3; SHAPE_SNR = 10.0; SHAPE_FRAC = 0.02
H = 5

Yg, Xg = np.mgrid[0:N, 0:N].astype(float)
FX, FY = Xg.ravel(), Yg.ravel()
RR = np.hypot(Xg - C0, Yg - C0)
REG = (np.abs(Xg - C0) <= RW) & (np.abs(Yg - C0) <= RW)
RX, RY = Xg[REG], Yg[REG]


def _dct_basis(X, Y):
    x = (X + 0.5) / N; y = (Y + 0.5) / N
    cols = []
    for m in range(5):
        for n in range(5 - m):
            cols.append(np.cos(np.pi * m * x) * np.cos(np.pi * n * y))
    return np.stack(cols, axis=1)


BREG = _dct_basis(RX, RY); BFULL = _dct_basis(FX, FY)
_bn = np.sqrt((BREG ** 2).sum(0))
BREG = BREG / _bn[None, :]; BFULL = BFULL / _bn[None, :]
_c = {}


def _prep(P):
    key = P.tobytes()
    if key not in _c:
        if len(_c) > 4:
            _c.clear()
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
        pn = np.sqrt((P ** 2).sum())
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


def _solve_nonneg(A, d, w, nstar):
    Aw = A * w[:, None]; dw = d * w
    m = A.shape[1]
    active = np.ones(m, bool)
    vals = np.zeros(m)
    for _ in range(nstar + 2):
        cols = np.nonzero(active)[0]
        if cols.size == 0:
            break
        s = np.linalg.lstsq(Aw[:, cols], dw, rcond=None)[0]
        vals[:] = 0.0
        vals[cols] = s
        neg = active[:nstar] & (vals[:nstar] < -1e-9)
        if not neg.any():
            break
        idx = np.nonzero(neg)[0]
        active[idx[np.argmin(vals[idx])]] = False
    return vals


def _fit(S, sd, tab, pn, xs, ys, x0, y0, refine=True):
    d = S[REG]; nstar = 1 + len(xs)
    Mc = _render(tab, [C0], [C0], RX, RY)[:, 0]

    def build(xv, yv):
        if len(xv):
            Mn = _render(tab, xv, yv, RX, RY)
            return np.c_[Mc[:, None], Mn, BREG]
        return np.c_[Mc[:, None], BREG]

    A = build(xs, ys)
    w = np.ones(d.size) / max(sd, 1e-12)
    sol = _solve_nonneg(A, d, w, nstar)
    for _ in range(2):
        model = A @ sol
        var = sd ** 2 + (ALPHA * np.maximum(model, 0.0)) ** 2
        z = np.abs(d - model) / np.sqrt(np.maximum(var, 1e-30))
        rob = 1.0 / (1.0 + (z / ROB) ** 2)
        w = np.sqrt(rob / np.maximum(var, 1e-30))
        sol = _solve_nonneg(A, d, w, nstar)

    if refine and len(xs):
        f = sol[:nstar]
        pos = np.nonzero(f[1:] > 1e-9)[0]
        if pos.size:
            _, Mx, My = _render(tab, xs, ys, RX, RY, deriv=True)
            Dx = Mx[:, pos] * f[1 + pos][None, :]
            Dy = My[:, pos] * f[1 + pos][None, :]
            J = np.c_[A, Dx, Dy]
            Jw = J * w[:, None]
            nb = A.shape[1]; k = pos.size
            lam = 1e-3 * (np.abs(Jw).max() + 1e-12)
            st = np.linalg.lstsq(
                np.r_[Jw, np.diag(np.r_[np.zeros(nb), np.full(2 * k, lam)])],
                np.r_[(d - A @ sol) * w, np.zeros(nb + 2 * k)],
                rcond=None)[0]
            dx = np.clip(st[nb:nb + k], -0.35, 0.35)
            dy = np.clip(st[nb + k:nb + 2 * k], -0.35, 0.35)
            xs = xs.copy(); ys = ys.copy()
            xs[pos] += dx; ys[pos] += dy
            xs = np.clip(xs, x0 - 1.5, x0 + 1.5)
            ys = np.clip(ys, y0 - 1.5, y0 + 1.5)
            for q in range(len(xs)):
                dxc = xs[q] - C0; dyc = ys[q] - C0
                dd = np.hypot(dxc, dyc) + 1e-9
                if dd < MINC:
                    sc = MINC / dd
                    xs[q] = C0 + dxc * sc; ys[q] = C0 + dyc * sc
            if len(xs) > 1:
                for _ in range(2):
                    for a in range(len(xs)):
                        for b in range(a + 1, len(xs)):
                            vx = xs[b] - xs[a]; vy = ys[b] - ys[a]
                            dd = np.hypot(vx, vy) + 1e-9
                            if dd < 1.0:
                                shx = 0.5 * (1.0 - dd) * vx / dd
                                shy = 0.5 * (1.0 - dd) * vy / dd
                                xs[a] -= shx; xs[b] += shx
                                ys[a] -= shy; ys[b] += shy
                for q in range(len(xs)):
                    dxc = xs[q] - C0; dyc = ys[q] - C0
                    dd = np.hypot(dxc, dyc) + 1e-9
                    if dd < MINC:
                        sc = MINC / dd
                        xs[q] = C0 + dxc * sc; ys[q] = C0 + dyc * sc
            A = build(xs, ys)
            sol = _solve_nonneg(A, d, w, 1 + len(xs))

    sh_idx = np.zeros(0, dtype=int)
    if len(xs):
        f = sol[:1 + len(xs)]
        cand = []
        fnoise = sd / max(pn, 1e-12)
        for q in range(len(xs)):
            dist = np.hypot(xs[q] - C0, ys[q] - C0)
            fq = f[1 + q]
            if dist < 16.0 and fq > SHAPE_SNR * fnoise:
                cand.append((fq / (1.0 + (dist / 8.0) ** 2), q))
        cand.sort(reverse=True)
        if cand:
            sh_idx = np.array([q for _, q in cand[:SHAPE_MAX]], dtype=int)
            ns = len(sh_idx)
            Mxx, Mxy, Myy = _render_shapes(tab, xs[sh_idx], ys[sh_idx], RX, RY)
            SC = np.empty((d.size, 3 * ns))
            for t in range(ns):
                SC[:, 3 * t] = Mxx[:, t]
                SC[:, 3 * t + 1] = Mxy[:, t]
                SC[:, 3 * t + 2] = Myy[:, t]
            nstar = 1 + len(xs)
            Araw = np.c_[A[:, :nstar], SC, A[:, nstar:]]
            nsh = 3 * ns
            ntot = Araw.shape[1]
            Prows = np.zeros((nsh, ntot))
            Prows[np.arange(nsh), nstar + np.arange(nsh)] = 1.0
            A_aug = np.r_[Araw, Prows]
            d_aug = np.r_[d, np.zeros(nsh)]
            std_sh = np.empty(nsh)
            for t, q in enumerate(sh_idx):
                fq = max(abs(f[1 + q]), fnoise)
                std_sh[3 * t:3 * t + 3] = SHAPE_FRAC * fq
            prior_w = 1.0 / np.maximum(std_sh, 1e-30)
            w_full = np.r_[w, prior_w]
            sol = _solve_nonneg(A_aug, d_aug, w_full, nstar)
            for _ in range(2):
                model = Araw @ sol
                var = sd ** 2 + (ALPHA * np.maximum(model, 0.0)) ** 2
                z = np.abs(d - model) / np.sqrt(np.maximum(var, 1e-30))
                rob = 1.0 / (1.0 + (z / ROB) ** 2)
                wd = np.sqrt(rob / np.maximum(var, 1e-30))
                sol = _solve_nonneg(A_aug, d_aug, np.r_[wd, prior_w], nstar)
    return xs, ys, sol, A, sh_idx


def _model(tab, xs, ys, sol, sh_idx, X, Y, B, central=True):
    nstar = 1 + len(xs)
    m = np.zeros(X.size)
    if central:
        m += _render(tab, [C0], [C0], X, Y)[:, 0] * sol[0]
    if len(xs):
        m += _render(tab, xs, ys, X, Y) @ sol[1:nstar]
    ns = len(sh_idx)
    if ns:
        Mxx, Mxy, Myy = _render_shapes(tab, xs[sh_idx], ys[sh_idx], X, Y)
        coef = sol[nstar:nstar + 3 * ns].reshape(ns, 3)
        m += Mxx @ coef[:, 0] + Mxy @ coef[:, 1] + Myy @ coef[:, 2]
    m += B @ sol[nstar + 3 * ns:]
    return m


def _local_global_model(tab, xs, ys, sol, sh_idx, loc_q, X, Y):
    if len(loc_q) == 0:
        return np.zeros(X.size)
    n = len(xs); f = sol[1:1 + n]
    m = _render(tab, xs[loc_q], ys[loc_q], X, Y) @ f[loc_q]
    ns = len(sh_idx)
    if ns:
        nstar = 1 + n
        coef = sol[nstar:nstar + 3 * ns].reshape(ns, 3)
        ls = set(int(q) for q in loc_q)
        sel = [t for t, q in enumerate(sh_idx) if int(q) in ls]
        if sel:
            qs = [int(sh_idx[t]) for t in sel]
            Mxx, Mxy, Myy = _render_shapes(tab, xs[qs], ys[qs], X, Y)
            c = coef[sel]
            m += Mxx @ c[:, 0] + Mxy @ c[:, 1] + Myy @ c[:, 2]
    return m


def _local_joint(y, sd, tab, LX, LY, x_init, y_init, f_init, fnoise):
    nloc = len(x_init)
    px = np.r_[C0, x_init].astype(float)
    py = np.r_[C0, y_init].astype(float)
    nstar = 1 + nloc
    prior_x = px.copy(); prior_y = py.copy()

    cand = []
    for q in range(nloc):
        dist = np.hypot(x_init[q] - C0, y_init[q] - C0)
        fq = f_init[q]
        if fq > SHAPE_SNR * fnoise:
            cand.append((fq / (1.0 + (dist / 8.0) ** 2), q))
    cand.sort(reverse=True)
    sh_loc = np.array([q for _, q in cand[:SHAPE_MAX]], dtype=int)
    nsh = 3 * len(sh_loc)
    std_sh = np.empty(nsh)
    for t, q in enumerate(sh_loc):
        std_sh[3 * t:3 * t + 3] = SHAPE_FRAC * max(abs(f_init[q]), fnoise)
    prior_w = 1.0 / np.maximum(std_sh, 1e-30) if nsh else np.zeros(0)

    u = (LX - C0) / 9.0; v = (LY - C0) / 9.0
    BG = np.c_[np.ones(LX.size), u, v]

    def make_A(xv, yv):
        cols = [_render(tab, xv, yv, LX, LY)]
        if nsh:
            qs = [int(q) + 1 for q in sh_loc]
            Mxx, Mxy, Myy = _render_shapes(tab, xv[qs], yv[qs], LX, LY)
            SC = np.empty((LX.size, nsh))
            for t in range(len(qs)):
                SC[:, 3 * t] = Mxx[:, t]
                SC[:, 3 * t + 1] = Mxy[:, t]
                SC[:, 3 * t + 2] = Myy[:, t]
            cols.append(SC)
        cols.append(BG)
        return np.c_[tuple(cols)]

    def solve_amp(Araw, w):
        if nsh:
            ntot = Araw.shape[1]
            Pr = np.zeros((nsh, ntot))
            Pr[np.arange(nsh), nstar + np.arange(nsh)] = 1.0
            return _solve_nonneg(np.r_[Araw, Pr], np.r_[y, np.zeros(nsh)],
                                 np.r_[w, prior_w], nstar)
        return _solve_nonneg(Araw, y, w, nstar)

    w = np.ones(y.size) / max(sd, 1e-12)
    for it in range(2):
        Araw = make_A(px, py)
        s = solve_amp(Araw, w)
        for _ in range(2):
            mod = Araw @ s
            var = sd ** 2 + (ALPHA * np.maximum(mod, 0.0)) ** 2
            z = np.abs(y - mod) / np.sqrt(np.maximum(var, 1e-30))
            rob = 1.0 / (1.0 + (z / ROB) ** 2)
            w = np.sqrt(rob / np.maximum(var, 1e-30))
            s = solve_amp(Araw, w)

        _, Mx, My = _render(tab, px, py, LX, LY, deriv=True)
        ff = s[:nstar]
        Dx = Mx * ff[None, :]; Dy = My * ff[None, :]
        ntot = Araw.shape[1]
        J = np.c_[Araw, Dx, Dy]
        rows = [J * w[:, None]]
        rhs = [(y - Araw @ s) * w]
        if nsh:
            Pr = np.zeros((nsh, ntot + 2 * nstar))
            Pr[np.arange(nsh), nstar + np.arange(nsh)] = 1.0
            rows.append(Pr * prior_w[:, None])
            rhs.append(-prior_w * s[nstar:nstar + nsh])
        sig = np.full(nstar, 0.8); sig[0] = 0.5
        Ppos = np.zeros((2 * nstar, ntot + 2 * nstar))
        bpos = np.zeros(2 * nstar)
        for j in range(nstar):
            ww = 1.0 / sig[j]
            Ppos[j, ntot + j] = ww
            bpos[j] = -(px[j] - prior_x[j]) * ww
            Ppos[nstar + j, ntot + nstar + j] = ww
            bpos[nstar + j] = -(py[j] - prior_y[j]) * ww
        rows.append(Ppos); rhs.append(bpos)
        st = np.linalg.lstsq(np.r_[tuple(rows)], np.r_[tuple(rhs)], rcond=None)[0]
        dpx = np.clip(st[ntot:ntot + nstar], -0.35, 0.35)
        dpy = np.clip(st[ntot + nstar:], -0.35, 0.35)
        px = px + dpx; py = py + dpy
        px[0] = np.clip(px[0], C0 - 1.2, C0 + 1.2)
        py[0] = np.clip(py[0], C0 - 1.2, C0 + 1.2)
        for j in range(1, nstar):
            px[j] = np.clip(px[j], prior_x[j] - 1.5, prior_x[j] + 1.5)
            py[j] = np.clip(py[j], prior_y[j] - 1.5, prior_y[j] + 1.5)
            vx = px[j] - px[0]; vy = py[j] - py[0]
            dd = np.hypot(vx, vy) + 1e-9
            if dd < 0.75:
                sc = 0.75 / dd
                px[j] = px[0] + vx * sc; py[j] = py[0] + vy * sc

    Araw = make_A(px, py)
    s = solve_amp(Araw, w)
    for _ in range(2):
        mod = Araw @ s
        var = sd ** 2 + (ALPHA * np.maximum(mod, 0.0)) ** 2
        z = np.abs(y - mod) / np.sqrt(np.maximum(var, 1e-30))
        rob = 1.0 / (1.0 + (z / ROB) ** 2)
        w = np.sqrt(rob / np.maximum(var, 1e-30))
        s = solve_amp(Araw, w)
    return px, py, s, sh_loc


def _local_refit_neighbours(tab, px, py, s, sh_loc, X, Y):
    nstar = len(px)
    if nstar <= 1:
        return np.zeros(X.size)
    m = _render(tab, px[1:], py[1:], X, Y) @ s[1:nstar]
    nsh = 3 * len(sh_loc)
    if nsh:
        qs = [int(q) + 1 for q in sh_loc]
        Mxx, Mxy, Myy = _render_shapes(tab, px[qs], py[qs], X, Y)
        c = s[nstar:nstar + nsh].reshape(len(qs), 3)
        m += Mxx @ c[:, 0] + Mxy @ c[:, 1] + Myy @ c[:, 2]
    return m


def _local_measure(Tbox, sd, tab, X, Y):
    d = Tbox
    P0, Px, Py = _render(tab, [C0], [C0], X, Y, deriv=True)
    u = (X - C0) / 5.0; v = (Y - C0) / 5.0
    A = np.c_[P0[:, 0], Px[:, 0], Py[:, 0], np.ones(X.size), u, v]
    w = np.ones(d.size) / max(sd, 1e-12)
    sol = np.linalg.lstsq(A * w[:, None], d * w, rcond=None)[0]
    for _ in range(3):
        mod = A @ sol
        var = sd ** 2 + (ALPHA * np.maximum(mod, 0.0)) ** 2
        z = np.abs(d - mod) / np.sqrt(np.maximum(var, 1e-30))
        rob = 1.0 / (1.0 + (z / 2.8) ** 2)
        w = np.sqrt(rob / np.maximum(var, 1e-30))
        sol = np.linalg.lstsq(A * w[:, None], d * w, rcond=None)[0]
    return float(sol[0])


def estimate(S, P, sd):
    tab, pn, _ = _prep(P)
    S = np.asarray(S, float)
    sd = max(float(sd), 1e-12)
    fnoise = sd / max(pn, 1e-12)

    xs = np.zeros(0); ys = np.zeros(0); x0 = np.zeros(0); y0 = np.zeros(0)
    xs, ys, sol, A, sh_idx = _fit(S, sd, tab, pn, xs, ys, x0, y0, refine=False)

    for _ in range(ROUNDS):
        res = (S - _model(tab, xs, ys, sol, sh_idx, FX, FY, BFULL, True).reshape(N, N))
        snr = correlate(res, P, mode="constant") / (sd * pn)
        pk = (snr == maximum_filter(snr, 3)) & (snr > THR) & (RR <= DETR) & (RR >= MINC)
        jj, ii = np.nonzero(pk)
        order = np.argsort(-snr[jj, ii])
        cand = []
        for q in order:
            a = float(ii[q]); b = float(jj[q]); sc = float(snr[jj[q], ii[q]])
            if a < 2 or a > 45 or b < 2 or b > 45:
                continue
            dc = np.hypot(a - C0, b - C0)
            if dc < MINC:
                continue
            if dc < 2.2 and sc < THR_CLOSE:
                continue
            if len(xs) and np.any(np.hypot(xs - a, ys - b) < SEP):
                continue
            if any(np.hypot(a - u, b - v) < SEP for u, v in cand):
                continue
            cand.append((a, b))
            if len(cand) >= ADD_MAX:
                break
        room = MAXSTARS - len(xs)
        if not cand or room <= 0:
            break
        cand = cand[:room]
        nx = np.array([u for u, v in cand]); ny = np.array([v for u, v in cand])
        xs = np.r_[xs, nx]; ys = np.r_[ys, ny]
        x0 = np.r_[x0, nx]; y0 = np.r_[y0, ny]
        xs, ys, sol, A, sh_idx = _fit(S, sd, tab, pn, xs, ys, x0, y0, refine=True)
        if len(xs):
            f = sol[1:1 + len(xs)]
            keep = f > KEEP_SNR * fnoise
            if not keep.all():
                xs = xs[keep]; ys = ys[keep]; x0 = x0[keep]; y0 = y0[keep]
                xs, ys, sol, A, sh_idx = _fit(S, sd, tab, pn, xs, ys, x0, y0, refine=False)

    if len(xs):
        f = sol[1:1 + len(xs)]
        keep = f > KEEP_SNR * fnoise
        if not keep.all():
            xs = xs[keep]; ys = ys[keep]; x0 = x0[keep]; y0 = y0[keep]
            xs, ys, sol, A, sh_idx = _fit(S, sd, tab, pn, xs, ys, x0, y0, refine=False)

    full_nc = _model(tab, xs, ys, sol, sh_idx, FX, FY, BFULL, central=False).reshape(N, N)

    yy, xx = np.mgrid[24 - H:25 + H, 24 - H:25 + H]
    Xb = xx.ravel().astype(float); Yb = yy.ravel().astype(float)
    Sbox = S[24 - H:25 + H, 24 - H:25 + H].ravel()
    nc_box = full_nc[24 - H:25 + H, 24 - H:25 + H].ravel()

    if len(xs):
        loc_q = np.nonzero(np.hypot(xs - C0, ys - C0) <= 8.5)[0]
    else:
        loc_q = np.zeros(0, dtype=int)

    if len(loc_q):
        ly, lx = np.mgrid[24 - 9:24 + 10, 24 - 9:24 + 10]
        LX = lx.ravel().astype(float); LY = ly.ravel().astype(float)
        Tloc = S[24 - 9:24 + 10, 24 - 9:24 + 10].ravel() - \
               full_nc[24 - 9:24 + 10, 24 - 9:24 + 10].ravel() + \
               _local_global_model(tab, xs, ys, sol, sh_idx, loc_q, LX, LY)
        f_glob = sol[1:1 + len(xs)]
        px, py, ls, sh_loc = _local_joint(
            Tloc, sd, tab, LX, LY, xs[loc_q], ys[loc_q], f_glob[loc_q], fnoise)
        glob_box = _local_global_model(tab, xs, ys, sol, sh_idx, loc_q, Xb, Yb)
        new_box = _local_refit_neighbours(tab, px, py, ls, sh_loc, Xb, Yb)
        Tbox = Sbox - nc_box + glob_box - new_box
    else:
        Tbox = Sbox - nc_box

    val = _local_measure(Tbox, sd, tab, Xb, Yb)
    return max(val, 0.0)
