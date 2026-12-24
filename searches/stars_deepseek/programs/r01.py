import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, correlate, maximum_filter
from scipy.signal import correlate2d

N = 48; C0 = 24.0
H = 5; KS = 16
THR = 5.0; KEEP_T = 2.5; DMIN = 2.0; MAXP = 60

CG = np.exp(np.linspace(np.log(0.3), np.log(1000.0), 25))
JREF = 12; JSTAT = 6; CA = 0.6; CB = 1.5

Yg, Xg = np.mgrid[0:N, 0:N].astype(float)
FX, FY = Xg.ravel(), Yg.ravel()
RR = np.hypot(Xg - C0, Yg - C0)

RFIT = RR <= 21.0
QX, QY = Xg[RFIT], Yg[RFIT]
DET = RR <= 18.0
RING = (RR > 4.0) & (np.abs(Xg - C0) <= 19.0) & (np.abs(Yg - C0) <= 19.0)

# Smooth background bases.  Column order: 1, u, v, u^2, u*v, v^2.
def _bgcols(x, y):
    u = (x - C0) / 20.0; v = (y - C0) / 20.0
    return np.c_[np.ones_like(u), u, v, u * u, u * v, v * v]

BGQ = _bgcols(QX, QY)
BGA = _bgcols(FX, FY)

_cache = {}

def _prep(P):
    key = P.tobytes()
    if key in _cache:
        return _cache[key]
    if len(_cache) > 4:
        _cache.clear()

    # Supersampled cubic table for rendering the profile at arbitrary positions.
    C = spline_filter(np.pad(P, 3), order=3)
    n = P.shape[0] + 6
    g = np.arange(0, (n - 1) * KS + 1) / KS
    GY, GX = np.meshgrid(g, g, indexing="ij")
    T = map_coordinates(C, [GY, GX], order=3, prefilter=False, mode="constant")
    Ty, Tx = np.gradient(T, 1.0 / KS)
    tab = (T, Tx, Ty, P.shape[0] // 2 + 3)

    # GLS filter bases inside the measurement box.
    m = 2 * H + 1
    Pc = P[12 - H:13 + H, 12 - H:13 + H].copy()
    gy, gx = np.gradient(P)
    gxs = gx[12 - H:13 + H, 12 - H:13 + H]
    gys = gy[12 - H:13 + H, 12 - H:13 + H]
    yy, xx = np.mgrid[-H:H + 1, -H:H + 1].astype(float)
    # Flux-preserving Gaussian-like dilation derivative.
    wd = -2.0 * Pc - (xx * gxs + yy * gys)

    u = xx.ravel() / float(H); v = yy.ravel() / float(H)
    cols = [
        Pc.ravel(), gxs.ravel(), gys.ravel(), wd.ravel(),
        np.ones(m * m), u, v, u * u, u * v, v * v
    ]
    B = np.stack(cols, axis=1).astype(float)
    pnorm = np.linalg.norm(B[:, 0]) + 1e-30
    for j in range(1, B.shape[1]):
        nj = np.linalg.norm(B[:, j])
        if nj > 0:
            B[:, j] *= pnorm / nj

    # Covariance of unresolved stars: PSF autocorrelation.
    A = correlate2d(P, P, mode="full")
    c0 = A.shape[0] // 2
    dy = yy.ravel()[:, None] - yy.ravel()[None, :]
    dx = xx.ravel()[:, None] - xx.ravel()[None, :]
    K = A[c0 + dy.astype(int), c0 + dx.astype(int)] / A[c0, c0]
    lam, U = np.linalg.eigh(K)
    lam = np.maximum(lam, -1e-12)
    UB = U.T @ B
    e0 = np.zeros(B.shape[1]); e0[0] = 1.0
    Ws = []
    for cl in CG:
        CiB = U @ (UB / (1.0 + cl * lam)[:, None])
        Qmat = B.T @ CiB
        w = CiB @ np.linalg.solve(Qmat, e0)
        Ws.append(w)
    Ws = np.asarray(Ws)

    PP = np.zeros((N, N))
    PP[12:37, 12:37] = P
    pn = np.sqrt((P ** 2).sum())
    ret = (tab, pn, Ws, PP)
    _cache[key] = ret
    return ret


def _render(tab, xs, ys, X, Y, deriv=False):
    T, Tx, Ty, c = tab
    L = T.shape[0] - 1
    xs = np.atleast_1d(xs); ys = np.atleast_1d(ys)
    u = (Y[:, None] - ys[None, :] + c) * KS
    v = (X[:, None] - xs[None, :] + c) * KS
    ok = (u >= 0) & (u < L) & (v >= 0) & (v < L)
    u = np.clip(u, 0.0, L - 1e-6)
    v = np.clip(v, 0.0, L - 1e-6)
    i = u.astype(int); j = v.astype(int)
    a = u - i; b = v - j

    def lk(arr):
        return (
            (arr[i, j] * (1.0 - b) + arr[i, j + 1] * b) * (1.0 - a)
            + (arr[i + 1, j] * (1.0 - b) + arr[i + 1, j + 1] * b) * a
        ) * ok

    if deriv:
        return lk(T), -lk(Tx), -lk(Ty)
    return lk(T)


def _peaks(img, P, pn, sd, xs, ys):
    snr = correlate(img, P, mode="constant") / (sd * pn + 1e-30)
    pk = (snr == maximum_filter(snr, 3)) & (snr > THR) & DET & (RR >= DMIN)
    jj, ii = np.nonzero(pk)
    order = np.argsort(-snr[jj, ii])
    out = []
    for q in order:
        a = float(ii[q]); b = float(jj[q])
        if len(xs) and np.any(np.hypot(xs - a, ys - b) <= 1.6):
            continue
        if any(np.hypot(a - c, b - d) <= 1.6 for c, d in out):
            continue
        out.append((a, b))
        if len(out) >= MAXP:
            break
    return out


def _fitg(tab, d, xs, ys, sd, its):
    # Model: fixed-position central profile + quadratic background + neighbour profiles.
    n = len(xs)
    nb = 7
    M0 = _render(tab, np.array([C0]), np.array([C0]), QX, QY)[:, 0]
    base = np.c_[M0, BGQ]
    x0, y0 = xs.copy(), ys.copy()

    for it in range(its + 1):
        if n:
            M, Mx, My = _render(tab, xs, ys, QX, QY, True)
            A = np.c_[base, M]
        else:
            A = base
        sol = np.linalg.lstsq(A, d, rcond=None)[0]
        if it == its or n == 0:
            break

        f = sol[nb:]
        resid = d - A @ sol
        idx = np.nonzero(f > 0.0)[0]
        if len(idx) == 0:
            break

        J = np.c_[A, Mx[:, idx] * f[idx], My[:, idx] * f[idx]]
        na = A.shape[1]
        k2 = len(idx)
        sc = 1e-3 * max(np.abs(J).max(), 1e-9)
        lam = np.r_[np.zeros(na), np.full(2 * k2, sc)]
        st = np.linalg.lstsq(
            np.r_[J, np.diag(lam)],
            np.r_[resid, np.zeros(na + 2 * k2)],
            rcond=None
        )[0]

        xs = xs.copy(); ys = ys.copy()
        xs[idx] += np.clip(st[na:na + k2], -0.4, 0.4)
        ys[idx] += np.clip(st[na + k2:na + 2 * k2], -0.4, 0.4)
        xs = np.clip(xs, x0 - 1.5, x0 + 1.5)
        ys = np.clip(ys, y0 - 1.5, y0 + 1.5)

        # Keep neighbours outside the protected central circle.
        if len(xs):
            ddx = xs - C0; ddy = ys - C0
            dd = np.hypot(ddx, ddy) + 1e-9
            push = dd < DMIN
            if np.any(push):
                fac = DMIN / dd[push]
                xs[push] = C0 + ddx[push] * fac
                ys[push] = C0 + ddy[push] * fac

    return xs, ys, sol


def estimate(S, P, sd):
    tab, pn, Ws, PP = _prep(P)
    S = np.asarray(S, float)
    d = S[RFIT]

    xs = np.zeros(0); ys = np.zeros(0)
    img = S - np.median(S[RFIT])
    new = _peaks(img, P, pn, sd, xs, ys)

    sol = None
    for rnd in range(2):
        if new:
            xs = np.r_[xs, [a for a, b in new]]
            ys = np.r_[ys, [b for a, b in new]]

        xs, ys, sol = _fitg(tab, d, xs, ys, sd, 2 if rnd == 0 else 1)
        f = sol[7:]
        keep = f > KEEP_T * sd / (pn + 1e-30)
        xs = xs[keep]; ys = ys[keep]
        xs, ys, sol = _fitg(tab, d, xs, ys, sd, 0)

        if rnd == 1:
            break

        nf = len(xs)
        f = sol[7:]
        M0all = _render(tab, np.array([C0]), np.array([C0]), FX, FY)[:, 0]
        model = M0all * sol[0] + BGA @ sol[1:7]
        if nf:
            Mfull = _render(tab, xs, ys, FX, FY)
            model += Mfull @ f
        res = (S - model.reshape(N, N))
        new = _peaks(res, P, pn, sd, xs, ys)
        if not new:
            break

    if sol is None:
        sol = np.zeros(7)
    nf = len(xs)
    if nf:
        f = sol[7:]
        Mf = _render(tab, xs, ys, FX, FY)
        Cl = S - (Mf @ f).reshape(N, N)
    else:
        Cl = S.copy()

    box = Cl[24 - H:25 + H, 24 - H:25 + H].ravel()
    Rs = Cl - (box @ Ws[JREF]) * PP
    w = Ws[JSTAT].reshape(2 * H + 1, 2 * H + 1)
    o = correlate(Rs, w, mode="nearest")[RING]
    t = 1.4826 * np.median(np.abs(o - np.median(o))) / (sd * np.sqrt((w ** 2).sum()) + 1e-30)
    c = np.clip(CA * (t ** CB), CG[0], CG[-1])
    j = int(np.round((np.log(c) - np.log(CG[0])) / (np.log(CG[1]) - np.log(CG[0]))))
    return float(box @ Ws[j])
