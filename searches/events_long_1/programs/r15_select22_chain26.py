# r15: r12 but basin selection in a 22 px window (chain 26 -> 20 -> 15 px kept)
"""Research library (not a judged program): native 128 px / 200 ms contrast maximisation with parameters."""
import numpy as np
import scipy.fft as _fft

_G = {}
_NS = (24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160)


def _grid(N):
    if N not in _G:
        k = 2.0 * np.pi * np.fft.fftfreq(N); kr = 2.0 * np.pi * np.fft.rfftfreq(N)
        RX = np.broadcast_to(kr[None, :], (N, kr.size)).copy(); RY = np.broadcast_to(k[:, None], (N, kr.size)).copy(); RW = np.ones(kr.size) * 2.0; RW[0] = 1.0
        if N % 2 == 0: RW[-1] = 1.0
        _G[N] = (RX, RY, RW, RX ** 2 + RY ** 2, RX * RX * RW, RX * RY * RW, RY * RY * RW)
    return _G[N]


def _idx(X, Y, N):
    a = X + N / 2; b = Y + N / 2; i = np.floor(a); j = np.floor(b); fa = a - i; fb = b - j
    ok = (i >= 0) & (j >= 0) & (i < N - 1) & (j < N - 1); k = (j * N + i).astype(np.int64); k[~ok] = 0
    return k, ((1 - fa) * (1 - fb) * ok, fa * (1 - fb) * ok, (1 - fa) * fb * ok, fa * fb * ok)


def _gather(I, k, c, N):
    f = I.ravel(); return f[k] * c[0] + f[k + 1] * c[1] + f[k + N] * c[2] + f[k + N + 1] * c[3]


# ---------------- start: pairwise cross-correlation of time slices on a velocity grid
_NB = 8; _NG = 64; _PX = 2.0


def coarse(x, y, t, p, a, vmax=700.0, step=25.0, maxlag=3, K=1):
    if isinstance(a, list):
        return [coarse_map(x, y, t, p, a, vmax, step, maxlag, K)]
    return coarse_map(x, y, t, p, [a], vmax, step, maxlag, K)[0]


def coarse_map(x, y, t, p, aa, vmax=700.0, step=25.0, maxlag=3, K=1, noedge=False):
    b = np.clip(((t + 0.1) / 0.2 * _NB).astype(int), 0, _NB - 1); tb = np.bincount(b, t, _NB) / np.maximum(np.bincount(b, minlength=_NB), 1)
    ix = np.clip(np.round(x / _PX).astype(int) + _NG // 2, 0, _NG - 1); iy = np.clip(np.round(y / _PX).astype(int) + _NG // 2, 0, _NG - 1); q = (p > 0).astype(int)
    key = ((q * _NB + b) * _NG + iy) * _NG + ix; nA = len(aa)
    I = np.stack([np.bincount(key, a, 2 * _NB * _NG * _NG) for a in aa]).reshape(nA, 2, _NB, _NG, _NG)
    fy = np.fft.fftfreq(_NG)[:, None]; fx = np.fft.rfftfreq(_NG)[None, :]; F = _fft.rfft2(I) * np.exp(-2 * (np.pi * 2.0 / _PX) ** 2 * (fx ** 2 + fy ** 2))
    g = np.arange(-vmax, vmax + 0.1, step); U, V = np.meshgrid(g, g, indexing="ij"); C = np.zeros((nA,) + U.shape)
    for i in range(_NB):
        for j in range(i + 1, min(i + 1 + maxlag, _NB)):
            R = _fft.irfft2((F[:, :, j] * np.conj(F[:, :, i])).sum(1), (_NG, _NG)); d = tb[j] - tb[i]
            X = U * d / _PX; Y = V * d / _PX; X0 = np.floor(X); Y0 = np.floor(Y); fx_ = X - X0; fy_ = Y - Y0; X0 = X0.astype(int) % _NG; Y0 = Y0.astype(int) % _NG; X1 = (X0 + 1) % _NG; Y1 = (Y0 + 1) % _NG
            C += (R[:, Y0, X0] * (1 - fx_) * (1 - fy_) + R[:, Y0, X1] * fx_ * (1 - fy_) + R[:, Y1, X0] * (1 - fx_) * fy_ + R[:, Y1, X1] * fx_ * fy_)
    return [_cands(Cc, g, step, K, noedge) for Cc in C]


def _cands(C, g, step, K, noedge=False):
    if K > 1:
        from scipy.ndimage import maximum_filter
        loc = (C == maximum_filter(C, 3, mode="nearest"))
        if noedge: loc[0, :] = loc[-1, :] = loc[:, 0] = loc[:, -1] = False
        if not loc.any(): loc[C.shape[0] // 2, C.shape[1] // 2] = True
        ii, jj = np.nonzero(loc); o = np.argsort(-C[ii, jj])[:K]
        return [_sub(C, g, step, i, j) for i, j in zip(ii[o], jj[o])]
    i, j = np.unravel_index(C.argmax(), C.shape); return _sub(C, g, step, i, j)


def _sub(C, g, step, i, j):
    i = min(max(i, 1), g.size - 2); j = min(max(j, 1), g.size - 2); best = np.array([g[i], g[j]])
    Z = C[i - 1:i + 2, j - 1:j + 2]; gx = (Z[2, 1] - Z[0, 1]) / 2; gy = (Z[1, 2] - Z[1, 0]) / 2; hxx = Z[2, 1] + Z[0, 1] - 2 * Z[1, 1]; hyy = Z[1, 2] + Z[1, 0] - 2 * Z[1, 1]
    hxy = (Z[2, 2] + Z[0, 0] - Z[2, 0] - Z[0, 2]) / 4; H = np.array([[hxx, hxy], [hxy, hyy]]); lam, Q = np.linalg.eigh(H); lam = np.minimum(lam, -0.05 * np.abs(lam).max() - 1e-30)
    d = -(Q @ ((Q.T @ np.array([gx, gy])) / lam)); return best + step * np.clip(d, -1, 1)


# ---------------- Newton contrast maximisation in the Fourier domain (gradient and Hessian exact for frozen window weights)
_SE = {}


def _self(N, s):
    # energy of one blurred bilinear splat (average over sub-pixel positions): the part of the contrast every event gives itself
    if (N, s) not in _SE:
        RX, RY, RW, K2 = _grid(N)[:4]; G = np.exp(-K2 * s * s) * RW; e = []
        for fa, fb in ((0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.25, 0.25)):
            I = np.zeros((N, N)); i = N // 2; I[i, i] = (1 - fa) * (1 - fb); I[i, i + 1] = fa * (1 - fb); I[i + 1, i] = (1 - fa) * fb; I[i + 1, i + 1] = fa * fb
            A = np.fft.rfft2(I); e.append(np.sum(np.abs(A) ** 2 * G))
        _SE[(N, s)] = float(np.mean(e))
    return _SE[(N, s)]


def _hash(t):
    # pseudo-random number in [0, 1) from the time stamp alone: thinning that does not depend on where an event is
    z = np.round(np.asarray(t) * 1e7) * 0.6180339887498949; return z - np.floor(z)


def _tap(X, A, B):
    q = np.clip((np.abs(X) - A) / (B - A), 0.0, 1.0); return 1.0 - q * q * (3.0 - 2.0 * q)


def wfun(X, Y, win):
    if win[0] == "g": return np.exp(-0.5 * (X * X + Y * Y) / win[1] ** 2)
    if win[0] == "s": return _tap(X, win[1], win[2]) * _tap(Y, win[1], win[2])
    if win[0] == "r": r = np.sqrt(X * X + Y * Y); return _tap(r, win[1], win[2])


def wext(win): return 2.6 * win[1] if win[0] == "g" else (win[2] * 1.42 if win[0] == "r" else win[2])


def solve(x, y, t, pq, u, v, win, sched, tw=None, cap=30000, smax=0.1, tol=0.03, margin=None, cov=True, ls=False, stepf=1.0, maxmove=None, cl=0.0):
    u0, v0 = u, v
    if not isinstance(win, tuple): win = ("g", float(win))
    ext = wext(win); J = np.eye(2) * 1e-12; V = np.eye(2); lam = -np.ones(2); F = 0.0; ntot = 0.0
    for sig, h, it in sched:
        mg = (sig * 3 + 4) if margin is None else margin
        d2 = np.maximum(np.abs(x - u * t), np.abs(y - v * t)); keep = d2 < ext + mg
        idx = np.nonzero(keep)[0]
        if idx.size > cap: idx = idx[_hash(t[idx]) < cap / idx.size]
        if idx.size < 6: return u, v, np.eye(2) * 1e6, 0.0, 0.0
        xs = x[idx] / h; ys = y[idx] / h; tl = t[idx]; pl = pq[idx]; tt = tl * tl; wt = 1.0 if tw is None else tw[idx]
        need = 2.0 * (ext + mg + 3 * sig) / h + 2; N = next((n for n in _NS if n >= need), _NS[-1])
        RX, RY, RW, K2, WXX, WXY, WYY = _grid(N); M = N * N; Gr = np.exp(-K2 * (sig / h) ** 2).astype(np.float32); G = Gr * RW.astype(np.float32)
        RX32 = RX.astype(np.float32); RY32 = RY.astype(np.float32)
        Fp = -np.inf; up = vp = None
        for n_ in range(it + (2 if ls else 0)):
            X = xs - u * tl / h; Y = ys - v * tl / h; w = wfun(X * h, Y * h, win) * wt
            k, c = _idx(X, Y, N); kk = k + pl * M
            I = np.empty((3, 2 * M))
            for q, ws in enumerate((w, w * tl, w * tt)):
                I[q] = np.bincount(kk, c[0] * ws, 2 * M) + np.bincount(kk + 1, c[1] * ws, 2 * M) + np.bincount(kk + N, c[2] * ws, 2 * M) + np.bincount(kk + N + 1, c[3] * ws, 2 * M)
            A, B, C = _fft.rfft2(I.reshape(3, 2, N, N).astype(np.float32))
            sw = np.bincount(pl, w, 2) ** 2 + 1e-12; ntot = float(w.sum()); s2 = np.bincount(pl, w * w, 2)
            F = float(np.sum((np.sum((A.real ** 2 + A.imag ** 2) * G, axis=(1, 2)) - _self(N, sig / h) * s2) / sw)) / M
            if ls and F < Fp and up is not None:
                u, v = 0.5 * (u + up), 0.5 * (v + vp); continue
            Fp, up, vp = F, u, v
            cA = np.conj(A); cAB = ((cA * B).imag * G).sum(0); Q = (B.real ** 2 + B.imag ** 2 - (cA * C).real).sum(0) * Gr
            g = -2.0 * np.array([np.sum(cAB * RX32, dtype=np.float64), np.sum(cAB * RY32, dtype=np.float64)])
            hxy = np.sum(Q * WXY); H = 2.0 * np.array([[np.sum(Q * WXX), hxy], [hxy, np.sum(Q * WYY)]])
            if cov and sig == sched[-1][0]:
                Gs = Gr * A * np.float32(M)
                D = _fft.irfft2(np.stack([Gs * (-1j * RX32), Gs * (-1j * RY32)]), s=(N, N)).reshape(2, 2 * M).astype(np.float64)
                gx = 2.0 * w * tl * _gather(D[0], kk, c, N); gy = 2.0 * w * tl * _gather(D[1], kk, c, N)
                if cl > 0:
                    cb = (np.floor(X * h / cl).astype(np.int64) * 4099 + np.floor(Y * h / cl).astype(np.int64)); _, inv = np.unique(cb, return_inverse=True)
                    gx = np.bincount(inv, gx); gy = np.bincount(inv, gy)
                J = np.array([[gx @ gx, gx @ gy], [gx @ gy, gy @ gy]]) / (h * h)
            g = g / h; H = H / (h * h)
            lam, V = np.linalg.eigh(H); lam = -np.maximum(np.abs(lam), 1e-6 * np.abs(lam).max() + 1e-300)
            s = -(V @ ((V.T @ g) / lam)); nr = np.hypot(*s); s = s * min(1.0, stepf * (sig / smax) / (nr + 1e-12)); u += s[0]; v += s[1]
            if maxmove is not None:
                dd = np.hypot(u - u0, v - v0)
                if dd > maxmove: u, v = u0 + (u - u0) * maxmove / dd, v0 + (v - v0) * maxmove / dd
            if nr < tol * sig: break
    Hi = V @ np.diag(1.0 / lam) @ V.T; return u, v, Hi @ J @ Hi + 1e-6 * np.eye(2), F, ntot


FULL = ((4.0, 4, 2), (4.0, 2, 2), (2.0, 2, 3), (1.0, 1, 3), (0.7, 1, 4))
FINE = ((2.0, 2, 3), (1.0, 1, 3), (0.7, 1, 4))


def dlepski(res, kappa, tau):
    # Lepski separately along the two principal axes of the narrowest window's covariance
    lam, Q = np.linalg.eigh(res[-1][2]); out = np.zeros(2)
    for k in range(2):
        q = Q[:, k]; rr = [(float(q @ np.array(r[:2])), float(q @ r[2] @ q)) for r in res]; o = 0.0; rem = 1.0
        for a in range(len(rr)):
            pa = 1.0
            for b in range(a + 1, len(rr)):
                c2_ = (rr[a][0] - rr[b][0]) ** 2 / rr[b][1]; pa *= 1.0 / (1.0 + np.exp(min((c2_ - kappa ** 2) / tau, 50.0)))
            if a == len(rr) - 1: pa = 1.0
            o += rem * pa * rr[a][0]; rem *= 1.0 - pa
        out += o * q
    return out


def lepski(res, kappa, tau):
    out = np.zeros(2); rem = 1.0
    for a in range(len(res)):
        ua = np.array(res[a][:2]); pa = 1.0
        for b in range(a + 1, len(res)):
            d = ua - np.array(res[b][:2]); c2_ = d @ np.linalg.solve(res[b][2], d); pa *= 1.0 / (1.0 + np.exp(min((c2_ - kappa ** 2) / tau, 50.0)))
        if a == len(res) - 1: pa = 1.0
        out += rem * pa * ua; rem *= 1.0 - pa
    return out


START = ((4.0, 4, 2), (2.0, 2, 3), (1.0, 1, 3))


def _estimate(x, y, t, p, wins=(("s", 6.0, 15.0), ("s", 12.0, 26.0), ("s", 20.0, 40.0)), sel=("s", 6.0, 15.0), K=3, kappa=2.2, tau=3.0, T=0.1, init_rs=(48.0, 20.0), cap=30000, ret=False, down=False, fine=None, start=None, fines=None, nmax=60000, D=None, Tmin=0.03, tflat=0.6):
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float); p = np.asarray(p, float)
    if t.size < 16: return 0.0, 0.0
    k = np.abs(t) <= T + 1e-9
    if k.sum() > nmax: k &= _hash(t) < nmax / k.sum()
    x, y, t, p = x[k], y[k], t[k], p[k]
    pq = (p <= 0).astype(np.int64); cands = []
    for r in init_rs:
        a0 = np.where((np.abs(x) < r) & (np.abs(y) < r), np.cos(np.pi * x / (2 * r)) ** 2 * np.cos(np.pi * y / (2 * r)) ** 2, 0.0)
        c = coarse(x, y, t, p, a0, K=K); cands += c if K > 1 else [c]
    best = None
    for c in cands:
        if best is not None and min(np.hypot(*(c - b)) for b in done) < 10: continue
        u, v, C, F, n = solve(x, y, t, pq, float(c[0]), float(c[1]), sel, START if start is None else start, cap=cap)
        done = [np.array([u, v])] + (done if best is not None else [])
        if best is None or F > best[0]: best = (F, u, v)
    u, v = best[1], best[2]; res = []; fine = FINE if fine is None else fine; tw = None
    if D is not None:
        Tv = float(np.clip(D / max(np.hypot(u, v), 1e-6), Tmin, 0.1)); tw = _tap(t, tflat * Tv, Tv)
    for j, wn in enumerate(wins[::-1] if down else wins):
        u, v, C, F, n = solve(x, y, t, pq, u, v, wn, fine if fines is None else fines[j], cap=cap, tw=tw); res.append((u, v, C))
    if not down: res = res[::-1]
    if ret: return res
    if len(res) == 1: return float(res[0][0]), float(res[0][1])
    o = lepski(res, kappa, tau); return float(o[0]), float(o[1])


P1 = dict(K=1, init_rs=(48.0,), sel=("s", 20.0, 40.0), down=True, wins=(("s", 6.0, 15.0), ("s", 12.0, 26.0)), kappa=0.001, tau=0.001, cap=12000,
          start=((4.0, 4, 2), (2.0, 2, 2)), fines=(((1.5, 1, 2),), ((1.0, 1, 2), (0.7, 1, 3))))
P2 = dict(P1, start=START, fines=None)
P3 = dict(P1, cap=30000)
P4 = dict(P3, D=20.0)
P5 = dict(P3, D=30.0)
P6 = dict(P4, init_rs=(24.0,), sel=("s", 12.0, 26.0))
P7 = dict(P4, init_rs=(48.0, 24.0), K=2, sel=("s", 12.0, 26.0), start=START)


def gridsearch(x, y, t, pq, win, step=40.0, vmax=640.0, nev=2000, h=4.0, chunk=256):
    """Contrast of the window on a velocity grid at coarse resolution (bilinear splat on h-px cells). Returns grid g and map F[iu, iv]."""
    ext = wext(win); g = np.arange(-vmax, vmax + 0.1, step); U, V = np.meshgrid(g, g, indexing="ij"); U = U.ravel(); V = V.ravel()
    k = (np.abs(x) < ext + vmax * 0.1 + 2) & (np.abs(y) < ext + vmax * 0.1 + 2); idx = np.nonzero(k)[0]
    if idx.size > nev: idx = idx[_hash(t[idx]) < nev / idx.size]
    xs, ys, ts, ps = x[idx], y[idx], t[idx], pq[idx]; N = int(np.ceil(2 * (ext + 2) / h)) + 2; M = 2 * N * N; F = np.empty(U.size)
    for a in range(0, U.size, chunk):
        u = U[a:a + chunk, None]; v = V[a:a + chunk, None]; S = u.shape[0]
        X = xs[None] - u * ts[None]; Y = ys[None] - v * ts[None]; w = wfun(X, Y, win)
        fx = X / h + N / 2; fy = Y / h + N / 2; i = np.clip(np.floor(fx), 0, N - 2); j = np.clip(np.floor(fy), 0, N - 2); ax = fx - i; ay = fy - j
        base = (np.arange(S)[:, None] * M + ps[None] * N * N + j * N + i).astype(np.int64)
        I = (np.bincount(base.ravel(), (w * (1 - ax) * (1 - ay)).ravel(), S * M) + np.bincount((base + 1).ravel(), (w * ax * (1 - ay)).ravel(), S * M)
             + np.bincount((base + N).ravel(), (w * (1 - ax) * ay).ravel(), S * M) + np.bincount((base + N + 1).ravel(), (w * ax * ay).ravel(), S * M)).reshape(S, M)
        F[a:a + chunk] = np.sum(I * I, 1) / (w.sum(1) ** 2 + 1e-9)
    return g, F.reshape(g.size, g.size)


def estimate2(x, y, t, p, K=3, init_rs=(48.0, 24.0), mid=("s", 12.0, 26.0), small=("s", 6.0, 15.0), cap=12000, nmax=60000, D=20.0, Tmin=0.03, tflat=0.6,
              kappa=2.2, tau=3.0, cscale=3.7, mode="lepski", ret=False, selsig=1.0, bmin=0.0, chain=(("s", 6.0, 15.0),), pick=-1, first=0, ls=False, stepf=1.0, mm=None, ccap=12000, big=None, chs=None, tol=0.03, rw=0.0, rwsig=1.5, tshort=None, tsc=1.0, cl=0.0, n0=0.0, tss=((1.0, 1, 2), (0.7, 1, 3)), noedge=False, merge=False, hot=False, tmid=False, selwin=None):
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float); p = np.asarray(p, float)
    if t.size < 16: return 0.0, 0.0
    k = np.abs(t) <= 0.1 + 1e-9
    if hot: k &= hotmask(x, y)
    if k.sum() > nmax: k &= _hash(t) < nmax / k.sum()
    x, y, t, p = x[k], y[k], t[k], p[k]; pq = (p <= 0).astype(np.int64); cands = []
    if t.size < 16 or np.ptp(t) < 0.01: return 0.0, 0.0
    if merge: pq = np.zeros_like(pq)
    aa = [np.where((np.abs(x) < r) & (np.abs(y) < r), np.cos(np.pi * x / (2 * r)) ** 2 * np.cos(np.pi * y / (2 * r)) ** 2, 0.0) for r in init_rs]
    for c in coarse_map(x, y, t, p, aa, K=K, noedge=noedge): cands += c
    sw_ = mid if selwin is None else selwin
    sols = []
    for c in cands:
        if any(np.hypot(c[0] - s[0], c[1] - s[1]) < 15 for s in sols): continue
        u, v, C, F, n = solve(x, y, t, pq, float(c[0]), float(c[1]), sw_, ((4.0, 4, 2), (2.0, 2, 2)), cap=ccap, cov=False, ls=ls, stepf=stepf, maxmove=mm)
        if any(np.hypot(u - s[0], v - s[1]) < 10 for s in sols): continue
        sols.append((u, v))
    best = None
    for (u, v) in sols:
        u, v, C, F, n = solve(x, y, t, pq, u, v, sw_, ((selsig, 1, 2),), cap=cap, cov=False)
        if best is None or F > best[0]: best = (F, u, v)
    u, v = best[1], best[2]; tw = None
    if D is not None:
        Tv = float(np.clip(D / max(np.hypot(u, v), 1e-6), Tmin, 0.1)); tw = _tap(t, tflat * Tv, Tv)
    if rw > 0:
        rg = support(x, y, t, pq, u, v, rwsig); rg = np.clip(rg, 0, 3.0) ** rw; tw = rg if tw is None else tw * rg
    res = []
    if big is not None:
        ub, vb, Cb, Fb, nb = solve(x, y, t, pq, u, v, big, ((1.0, 1, 2), (0.7, 1, 3)), cap=cap, tw=tw); res.append((ub, vb, Cb * cscale ** 2))
    for j, wn in enumerate((mid,) + tuple(chain)):
        u, v, C, F, n = solve(x, y, t, pq, u, v, wn, ((1.0, 1, 2), (0.7, 1, 3)) if chs is None else chs[j], cap=cap, tw=tw, tol=tol, cl=cl); res.append((u, v, C * cscale ** 2 * (1 + n0 / max(n, 1.0))))
    if tshort is not None:
        ts_ = _tap(t, 0.6 * tshort, tshort) * (1.0 if tw is None else tw)
        if tmid:
            r1 = res[1]; um_, vm_, Cm_, Fm_, nm_ = solve(x, y, t, pq, r1[0], r1[1], chain[0], tss, cap=cap, tw=ts_, tol=tol); res.insert(2, (um_, vm_, Cm_ * (cscale * tsc) ** 2))
        u, v, C, F, n = solve(x, y, t, pq, u, v, chain[-1], tss, cap=cap, tw=ts_, tol=tol, cl=cl); res.append((u, v, C * (cscale * tsc) ** 2 * (1 + n0 / max(n, 1.0))))
    if ret: return res, sols, best
    if mode == "pick": return float(res[pick][0]), float(res[pick][1])
    res = res[first:]
    if mode == "fixB":
        o = np.array(res[-1][:2], float); P = np.linalg.inv(res[-1][2]); acc = P @ o
        for r in res[:-1]:
            Pm = np.linalg.inv(r[2] + bmin ** 2 * np.eye(2)); P = P + Pm; acc = acc + Pm @ np.array(r[:2])
        o = np.linalg.solve(P, acc); return float(o[0]), float(o[1])
    if mode == "fuse":
        o = np.array(res[-1][:2], float); P = np.linalg.inv(res[-1][2]); acc = P @ o
        for r in res[:-1]:
            Pm = np.linalg.inv(r[2] + bmin ** 2 * np.eye(2)); P = P + Pm; acc = acc + Pm @ np.array(r[:2])
        o = np.linalg.solve(P, acc); return float(o[0]), float(o[1])
    o = dlepski(res, kappa, tau) if mode == "dlep" else lepski(res, kappa, tau); return float(o[0]), float(o[1])


def estimate3(x, y, t, p, K=3, init_rs=(48.0, 24.0), mid=("s", 12.0, 26.0), small=("s", 6.0, 15.0), cap=12000, nmax=60000, D=20.0, Tmin=0.03, tflat=0.6,
              selsched=((2.0, 2, 2), (1.0, 1, 3)), finsched=((0.7, 1, 4),), ret=False, soft=0.0):
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float); p = np.asarray(p, float)
    if t.size < 16: return 0.0, 0.0
    k = np.abs(t) <= 0.1 + 1e-9
    if k.sum() > nmax: k &= _hash(t) < nmax / k.sum()
    x, y, t, p = x[k], y[k], t[k], p[k]; pq = (p <= 0).astype(np.int64); cands = []
    aa = [np.where((np.abs(x) < r) & (np.abs(y) < r), np.cos(np.pi * x / (2 * r)) ** 2 * np.cos(np.pi * y / (2 * r)) ** 2, 0.0) for r in init_rs]
    for c in coarse_map(x, y, t, p, aa, K=K): cands += c
    sols = []
    for c in cands:
        if any(np.hypot(c[0] - s[0], c[1] - s[1]) < 15 for s in sols): continue
        u, v, C, F, n = solve(x, y, t, pq, float(c[0]), float(c[1]), mid, ((4.0, 4, 2), (2.0, 2, 2)), cap=cap, cov=False)
        if any(np.hypot(u - s[0], v - s[1]) < 10 for s in sols): continue
        sols.append((u, v))
    fin = []
    for (u, v) in sols:
        tw = None
        if D is not None:
            Tv = float(np.clip(D / max(np.hypot(u, v), 1e-6), Tmin, 0.1)); tw = _tap(t, tflat * Tv, Tv)
        u, v, C, F, n = solve(x, y, t, pq, u, v, small, selsched, cap=cap, cov=False, tw=tw)
        if any(np.hypot(u - s[1], v - s[2]) < 3 for s in fin): continue
        fin.append((F, u, v, tw))
    fin.sort(key=lambda a: -a[0]); F, u, v, tw = fin[0]
    u, v, C, F2, n = solve(x, y, t, pq, u, v, small, finsched, cap=cap, cov=False, tw=tw)
    if ret: return fin, (u, v)
    return float(u), float(v)


def estimate4(x, y, t, p, K=3, init_rs=(48.0, 24.0), mid=("s", 12.0, 26.0), small=("s", 6.0, 15.0), cap=12000, nmax=60000, D=20.0, Tmin=0.03, tflat=0.6,
              q=10.0, finsched=((2.0, 2, 3), (1.0, 1, 3), (0.7, 1, 4)), selsig=1.0, ret=False):
    """Outer events only choose where to look: the chosen basin is rounded to a q px/s grid and the answer is the 15 px window's own optimum from there."""
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float); p = np.asarray(p, float)
    if t.size < 16: return 0.0, 0.0
    k = np.abs(t) <= 0.1 + 1e-9
    if k.sum() > nmax: k &= _hash(t) < nmax / k.sum()
    x, y, t, p = x[k], y[k], t[k], p[k]; pq = (p <= 0).astype(np.int64); cands = []
    aa = [np.where((np.abs(x) < r) & (np.abs(y) < r), np.cos(np.pi * x / (2 * r)) ** 2 * np.cos(np.pi * y / (2 * r)) ** 2, 0.0) for r in init_rs]
    for c in coarse_map(x, y, t, p, aa, K=K): cands += c
    sols = []
    for c in cands:
        if any(np.hypot(c[0] - s[0], c[1] - s[1]) < 15 for s in sols): continue
        u, v, C, F, n = solve(x, y, t, pq, float(c[0]), float(c[1]), mid, ((4.0, 4, 2), (2.0, 2, 2)), cap=cap, cov=False)
        if any(np.hypot(u - s[0], v - s[1]) < 10 for s in sols): continue
        sols.append((u, v))
    best = None
    for (u, v) in sols:
        u, v, C, F, n = solve(x, y, t, pq, u, v, mid, ((selsig, 1, 2),), cap=cap, cov=False)
        if best is None or F > best[0]: best = (F, u, v)
    u, v = best[1], best[2]
    if q > 0: u, v = q * np.round(u / q), q * np.round(v / q)
    tw = None
    if D is not None:
        Tv = float(np.clip(D / max(np.hypot(u, v), 1e-6), Tmin, 0.1)); tw = _tap(t, tflat * Tv, Tv)
    u, v, C, F, n = solve(x, y, t, pq, u, v, small, finsched, cap=cap, cov=False, tw=tw)
    return float(u), float(v)


def localgrid(x, y, t, pq, win, centers, spacing=12.0, n=7, h=3.0, nev=1500, tw=None):
    """Window contrast (own energy removed, bilinear cells of h px) on small velocity grids around the given centres. Returns list of (F, u, v)."""
    ext = wext(win); o = (np.arange(n) - (n - 1) / 2) * spacing; out = []
    vm = max(np.hypot(c[0], c[1]) for c in centers) + spacing * n
    k = (np.abs(x) < ext + vm * 0.1 + 2) & (np.abs(y) < ext + vm * 0.1 + 2); idx = np.nonzero(k)[0]
    if idx.size > nev: idx = idx[_hash(t[idx]) < nev / idx.size]
    xs, ys, ts, ps = x[idx], y[idx], t[idx], pq[idx]; N = int(np.ceil(2 * (ext + 2) / h)) + 2; M = 2 * N * N
    U = np.concatenate([c[0] + np.repeat(o, n) for c in centers]); V = np.concatenate([c[1] + np.tile(o, n) for c in centers]); S = U.size
    X = xs[None] - U[:, None] * ts[None]; Y = ys[None] - V[:, None] * ts[None]; w = wfun(X, Y, win)
    if tw is not None: w = w * tw[idx][None]
    fx = X / h + N / 2; fy = Y / h + N / 2; i = np.clip(np.floor(fx), 0, N - 2); j = np.clip(np.floor(fy), 0, N - 2); ax = fx - i; ay = fy - j
    base = (np.arange(S)[:, None] * M + ps[None] * N * N + j * N + i).astype(np.int64)
    a00 = w * (1 - ax) * (1 - ay); a10 = w * ax * (1 - ay); a01 = w * (1 - ax) * ay; a11 = w * ax * ay
    I = (np.bincount(base.ravel(), a00.ravel(), S * M) + np.bincount((base + 1).ravel(), a10.ravel(), S * M)
         + np.bincount((base + N).ravel(), a01.ravel(), S * M) + np.bincount((base + N + 1).ravel(), a11.ravel(), S * M)).reshape(S, M)
    self_e = np.sum(a00 ** 2 + a10 ** 2 + a01 ** 2 + a11 ** 2, 1)
    F = (np.sum(I * I, 1) - self_e) / (w.sum(1) ** 2 + 1e-9)
    return U, V, F

CH3 = (("s", 9.0, 20.0), ("s", 6.0, 15.0))
P8 = dict(mm=30.0, chain=CH3)
P9 = dict(P8, chs=(((0.7, 1, 3),), ((0.7, 1, 3),), ((1.0, 1, 2), (0.7, 1, 3))), tol=0.1)
P10 = dict(P8, tol=0.1)
P11 = dict(P8, chs=(((0.7, 1, 3),), ((1.0, 1, 2), (0.7, 1, 3)), ((1.0, 1, 2), (0.7, 1, 3))), tol=0.1)
P12 = dict(P10, kappa=3.0)
P13 = dict(P10, chain=(("s", 9.0, 20.0), ("s", 6.0, 15.0), ("s", 4.0, 12.0)))
P14 = dict(P10, cscale=5.0)


def support(x, y, t, pq, u, v, sig=1.5, half=48):
    """How strongly each event sits on sharp structure at this velocity: blurred warped image of its polarity at the event, over its mean."""
    from scipy.ndimage import gaussian_filter
    X = x - u * t; Y = y - v * t; n = 2 * half; ok = (np.abs(X) < half - 1) & (np.abs(Y) < half - 1)
    ix = np.clip(np.round(X).astype(int) + half, 0, n - 1); iy = np.clip(np.round(Y).astype(int) + half, 0, n - 1)
    I = np.bincount((pq * n + iy) * n + ix, ok.astype(float), 2 * n * n).reshape(2, n, n); I = gaussian_filter(I, (0, sig, sig))
    val = I[pq, iy, ix]; m = val[ok].mean() if ok.any() else 1.0
    return np.where(ok, val / (m + 1e-12), 1.0)
P15 = dict(P10, rw=1.0)
P16 = dict(P10, rw=0.5)
P17 = dict(P10, tshort=0.05)
P18 = dict(P17, tsc=2.0)
P19 = dict(P17, tsc=3.0)
P20 = dict(P19, tshort=0.04)
P21 = dict(P19, tsc=4.0)
P22 = dict(P19, n0=300.0)
P23 = dict(P19, n0=1000.0)
P24 = dict(P19, chs=(((1.5, 1, 2), (1.0, 1, 3)),) * 3)
P25 = dict(P19, chs=(((1.2, 1, 2), (0.85, 1, 3)),) * 3)
P26 = dict(P24, chs=(((1.5, 1, 2), (1.0, 1, 5)),) * 3)
P27 = dict(P24, tss=((1.0, 1, 3),))
P28 = dict(P24, chs=(((1.5, 1.5, 2), (1.0, 1, 3)),) * 3)
P29 = dict(P28, cap=8000)
P30 = dict(P29, mode="dlep")
P31 = dict(P29, D=None)
P32 = dict(P29, selsig=1.5)
P33 = dict(P29, mid=("s", 14.0, 30.0))
P34 = dict(P29, noedge=True)
P35 = dict(P32, noedge=True)
P36 = dict(P34, D=1e9)
P37 = dict(P36, merge=True)
P38 = dict(P36, K=4)
P39 = dict(P36, init_rs=(48.0, 24.0, 14.0))
P40 = dict(P36, cscale=3.0)
P41 = dict(P36, kappa=1.8)
P42 = dict(P36, tsc=2.0)


def hotmask(x, y, cmin=20, ratio=6.0):
    """Events of isolated hyperactive pixels (many events on one pixel, few on its 8 neighbours): False = drop."""
    from scipy.ndimage import uniform_filter
    ix = np.round(x).astype(np.int64); iy = np.round(y).astype(np.int64); x0, y0 = ix.min() - 1, iy.min() - 1; W = ix.max() - x0 + 2; H = iy.max() - y0 + 2
    C = np.bincount((iy - y0) * W + (ix - x0), minlength=H * W).reshape(H, W).astype(float)
    nb = uniform_filter(C, 3, mode="constant") * 9 - C; hot = (C >= cmin) & (C >= ratio * (nb / 8.0 + 1.0))
    return ~hot[iy - y0, ix - x0]


P43 = dict(P36, hot=True)
P44 = dict(P43, mid=("s", 11.0, 24.0), chain=(("s", 8.0, 18.0), ("s", 5.0, 13.0)))
P45 = dict(P43, mid=("s", 13.0, 28.0), chain=(("s", 10.0, 22.0), ("s", 7.0, 16.0)))
P46 = dict(P43, tau=6.0)
P47 = dict(P43, tau=1.5)
P48 = dict(P43, tmid=True)
P49 = dict(P43, first=1)
P50 = dict(P43, init_rs=(32.0, 16.0))
P51 = dict(P43, mid=("s", 10.0, 22.0), chain=(("s", 9.0, 20.0), ("s", 6.0, 15.0)))
P52 = dict(P43, mid=("s", 9.0, 20.0), chain=(("s", 7.5, 17.5), ("s", 6.0, 15.0)))
P53 = dict(P43, mid=("s", 11.0, 24.0), chain=(("s", 9.0, 20.0), ("s", 6.0, 15.0)))
P54 = dict(P43, selwin=("s", 10.0, 22.0))


_KW = dict(**P54)


def estimate(x, y, t, p):
    return estimate2(x, y, t, p, **_KW)
