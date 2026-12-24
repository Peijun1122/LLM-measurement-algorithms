"""Global sparse deblending followed by an adaptive GLS profile filter on the central 11x11 box."""
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, correlate, maximum_filter
from scipy.signal import correlate2d

N = 48; C0 = 24.0; K = 16
RW = 20.0; DETR = 18.0; THR = 4.5; THR_CLOSE = 6.0
MINC = 1.15; SEP = 1.4; MAXSTARS = 30; ADD_MAX = 8; ROUNDS = 3
ALPHA = 0.05; HUBER = 3.5; WEAK = 2.2

H = 5; JREF = 12; JSTAT = 6; CA = 0.6; CB = 1.5
CG = np.exp(np.linspace(np.log(0.3), np.log(1000.0), 25))

Yg, Xg = np.mgrid[0:N, 0:N].astype(float)
FX, FY = Xg.ravel(), Yg.ravel()
REG = (np.abs(Xg - C0) <= RW) & (np.abs(Yg - C0) <= RW)
RX, RY = Xg[REG], Yg[REG]
RR = np.hypot(Xg - C0, Yg - C0)
RING = (RR > 4.0) & (np.abs(Xg - C0) <= 19) & (np.abs(Yg - C0) <= 19)


def _bg(X, Y):
    u = (X - C0) / 20.0
    v = (Y - C0) / 20.0
    return np.c_[np.ones(X.size), u, v, u * u, u * v, v * v]


BREG = _bg(RX, RY)
BFULL = _bg(FX, FY)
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
        tab = (T, Tx, Ty, P.shape[0] // 2 + 3)
        pn = np.sqrt((P ** 2).sum())

        # Local adaptive GLS weights in the central 11x11 box.
        m = 2 * H + 1
        A = correlate2d(P, P, mode="full")
        c = A.shape[0] // 2
        Y, X = np.mgrid[-H:H + 1, -H:H + 1]
        dy = Y.ravel()[:, None] - Y.ravel()[None]
        dx = X.ravel()[:, None] - X.ravel()[None]
        Kc = A[c + dy, c + dx] / A[c, c]
        pp = P[12 - H:13 + H, 12 - H:13 + H].ravel()
        B = np.c_[pp, np.ones(m * m), X.ravel().astype(float), Y.ravel().astype(float)]
        lam, U = np.linalg.eigh(Kc)
        UB = U.T @ B
        Ws = []
        for cl in CG:
            CiB = U @ (UB / (1.0 + cl * lam)[:, None])
            Ws.append((CiB @ np.linalg.inv(B.T @ CiB))[:, 0])
        Ws = np.array(Ws)
        PP = np.zeros((N, N))
        PP[12:37, 12:37] = P
        _c[key] = (tab, pn, P, Ws, PP)
    return _c[key]


def _render(tab, xs, ys, X, Y, deriv=False):
    T, Tx, Ty, c = tab
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    if xs.size == 0:
        z = np.zeros((X.size, 0))
        return (z, z, z) if deriv else z
    L = T.shape[0] - 1
    u = (Y[:, None] - ys[None, :] + c) * K
    v = (X[:, None] - xs[None, :] + c) * K
    ok = (u >= 0) & (u < L) & (v >= 0) & (v < L)
    u = np.clip(u, 0, L - 1e-6)
    v = np.clip(v, 0, L - 1e-6)
    i = u.astype(int)
    j = v.astype(int)
    a = u - i
    b = v - j

    def lk(A):
        return ((A[i, j] * (1 - b) + A[i, j + 1] * b) * (1 - a) +
                (A[i + 1, j] * (1 - b) + A[i + 1, j + 1] * b) * a) * ok

    if deriv:
        return lk(T), -lk(Tx), -lk(Ty)
    return lk(T)


def _solve_nonneg(A, d, w, nstar):
    Aw = A * w[:, None]
    dw = d * w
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


def _fit(S, sd, tab, xs, ys, x0, y0, refine=True):
    d = S[REG]
    n = 1 + len(xs)
    Mc = _render(tab, [C0], [C0], RX, RY)[:, 0]
    if len(xs):
        Mn = _render(tab, xs, ys, RX, RY)
        A = np.c_[Mc[:, None], Mn, BREG]
    else:
        A = np.c_[Mc[:, None], BREG]
    w = np.ones(d.size) / max(sd, 1e-12)
    sol = _solve_nonneg(A, d, w, n)
    for _ in range(2):
        model = A @ sol
        mp = np.maximum(model, 0.0)
        var = sd ** 2 + (ALPHA * mp) ** 2
        res = d - model
        z = np.abs(res) / np.sqrt(var)
        rob = np.where(z > HUBER, HUBER / np.maximum(z, 1e-12), 1.0)
        w = rob / np.sqrt(np.maximum(var, 1e-20))
        sol = _solve_nonneg(A, d, w, n)
    if refine and len(xs):
        f = sol[:n]
        pos = np.nonzero(f[1:] > 1e-9)[0]
        if pos.size:
            _, Mx, My = _render(tab, xs, ys, RX, RY, deriv=True)
            Dx = Mx[:, pos] * f[1 + pos][None, :]
            Dy = My[:, pos] * f[1 + pos][None, :]
            J = np.c_[A, Dx, Dy]
            r = d - A @ sol
            Jw = J * w[:, None]
            k = pos.size
            nb = A.shape[1]
            lam = 1e-3 * (np.abs(Jw).max() + 1e-12)
            reg = np.r_[np.zeros(nb), np.full(2 * k, lam)]
            st = np.linalg.lstsq(np.r_[Jw, np.diag(reg)],
                                 np.r_[r * w, np.zeros(nb + 2 * k)], rcond=None)[0]
            dxs = np.clip(st[nb:nb + k], -0.35, 0.35)
            dys = np.clip(st[nb + k:nb + 2 * k], -0.35, 0.35)
            xs = xs.copy()
            ys = ys.copy()
            xs[pos] += dxs
            ys[pos] += dys
            xs = np.clip(xs, x0 - 1.5, x0 + 1.5)
            ys = np.clip(ys, y0 - 1.5, y0 + 1.5)
            for q in range(len(xs)):
                dxc = xs[q] - C0
                dyc = ys[q] - C0
                dd = np.hypot(dxc, dyc) + 1e-9
                if dd < MINC:
                    sc = MINC / dd
                    xs[q] = C0 + dxc * sc
                    ys[q] = C0 + dyc * sc
            if len(xs) > 1:
                for _ in range(2):
                    for a in range(len(xs)):
                        for b in range(a + 1, len(xs)):
                            vx = xs[b] - xs[a]
                            vy = ys[b] - ys[a]
                            dd = np.hypot(vx, vy) + 1e-9
                            if dd < 1.0:
                                sh = 0.5 * (1.0 - dd) * vx / dd
                                sh2 = 0.5 * (1.0 - dd) * vy / dd
                                xs[a] -= sh
                                xs[b] += sh
                                ys[a] -= sh2
                                ys[b] += sh2
            A = np.c_[Mc[:, None], _render(tab, xs, ys, RX, RY), BREG]
            sol = _solve_nonneg(A, d, w, 1 + len(xs))
    return xs, ys, sol, A


def _residual_full(S, tab, xs, ys, sol):
    n = 1 + len(xs)
    m = _render(tab, [C0], [C0], FX, FY)[:, 0] * sol[0]
    if len(xs):
        m = m + _render(tab, xs, ys, FX, FY) @ sol[1:n]
    m = m + BFULL @ sol[n:]
    return S - m.reshape(N, N)


def estimate(S, P, sd):
    tab, pn, _, Ws, PP = _prep(P)
    S = np.asarray(S, float)
    sd = max(float(sd), 1e-12)
    xs = np.zeros(0)
    ys = np.zeros(0)
    x0 = np.zeros(0)
    y0 = np.zeros(0)
    xs, ys, sol, A = _fit(S, sd, tab, xs, ys, x0, y0, refine=False)

    for _ in range(ROUNDS):
        res = _residual_full(S, tab, xs, ys, sol)
        mf = correlate(res, P, mode="constant")
        snr = mf / (sd * pn)
        pk = (snr == maximum_filter(snr, 3)) & (snr > THR) & (RR <= DETR) & (RR >= MINC)
        jj, ii = np.nonzero(pk)
        order = np.argsort(-snr[jj, ii])
        cand = []
        for q in order:
            a = float(ii[q])
            b = float(jj[q])
            s = float(snr[jj[q], ii[q]])
            if a < 2 or a > 45 or b < 2 or b > 45:
                continue
            dc = np.hypot(a - C0, b - C0)
            if dc < MINC:
                continue
            if dc < 2.2 and s < THR_CLOSE:
                continue
            if len(xs) and np.any(np.hypot(xs - a, ys - b) < SEP):
                continue
            if any(np.hypot(a - u, b - v) < SEP for u, v in cand):
                continue
            cand.append((a, b))
            if len(cand) >= ADD_MAX:
                break
        if not cand:
            break
        room = MAXSTARS - len(xs)
        if room <= 0:
            break
        cand = cand[:room]
        nx = np.array([u for u, v in cand])
        ny = np.array([v for u, v in cand])
        xs = np.r_[xs, nx]
        ys = np.r_[ys, ny]
        x0 = np.r_[x0, nx]
        y0 = np.r_[y0, ny]
        xs, ys, sol, A = _fit(S, sd, tab, xs, ys, x0, y0, refine=True)
        if len(xs):
            f = sol[1:1 + len(xs)]
            keep = f > WEAK * sd * pn
            if not keep.all():
                xs = xs[keep]
                ys = ys[keep]
                x0 = x0[keep]
                y0 = y0[keep]
                xs, ys, sol, A = _fit(S, sd, tab, xs, ys, x0, y0, refine=False)

    if len(xs):
        f = sol[1:1 + len(xs)]
        keep = f > WEAK * sd * pn
        if not keep.all():
            xs = xs[keep]
            ys = ys[keep]
            x0 = x0[keep]
            y0 = y0[keep]
            xs, ys, sol, A = _fit(S, sd, tab, xs, ys, x0, y0, refine=False)

    # Clean only neighbours and smooth background; keep the central light in T.
    n = len(xs)
    model = np.zeros(N * N)
    if n:
        model += _render(tab, xs, ys, FX, FY) @ sol[1:1 + n]
    model += BFULL @ sol[1 + n:]
    T = S - model.reshape(N, N)

    box = T[24 - H:25 + H, 24 - H:25 + H].ravel()
    ref = float(box @ Ws[JREF])
    Rs = T - ref * PP
    w = Ws[JSTAT].reshape(2 * H + 1, 2 * H + 1)
    o = correlate(Rs, w, mode="nearest")[RING]
    med = np.median(o)
    t = 1.4826 * np.median(np.abs(o - med)) / (sd * np.sqrt((w ** 2).sum()) + 1e-20)
    clutter = np.clip(CA * max(t, 0.0) ** CB, CG[0], CG[-1])
    j = int(np.round((np.log(clutter) - np.log(CG[0])) /
                     (np.log(CG[1]) - np.log(CG[0]))))
    j = max(0, min(len(CG) - 1, j))
    val = float(box @ Ws[j])
    return max(val, 0.0)
