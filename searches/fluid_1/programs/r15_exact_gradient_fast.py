import numpy as np
from scipy import ndimage as nd
from scipy.ndimage import map_coordinates, median_filter
import scipy.fft as sfft
# idea: wide context only chooses the basin; the central data decide the value. Everything before the robust fit is linear.
# 1. images: A - G and B - G (full background subtraction: static background is a zero-motion attractor), then a linear
#    high-pass (minus Gaussian blur, sigma 6) on the whole 128 window; nonlinear filters (top-hat, clipping) broke the
#    exact following of a push.
# 2. guide: four passes of window deformation (64, 32, 16, 12 px windows; 5, 9, 9, 7 nodes per side; median
#    validation, only the needed region warped) -> displacement and gradient at the centre.
# 3. starts on the central 48x48: the guide, correlation peaks with a wide (sigma 8) and a narrow (sigma 5) weight,
#    the midpoint of the two strongest peaks, and shear starts (top narrow peak and midpoint with +-3 px per 10 px shear
#    across the flow direction); translation-only starts from the guide and the top peak.
# 4. robust (Cauchy) affine Lucas-Kanade, Levenberg-Marquardt, Gaussian weight sigma 5.5, stages
#    with smoothing 0.8 (cubic warps, 6 iterations) then none (quintic spline warps, 8 iterations: closer to the exact
#    shift of under-sampled particle
#    images; stronger smoothing pulled into wrong basins). In the unsmoothed stage the Jacobian uses the exact
#    gradient of B at the warped positions (4th-order differences, warped with the same quintic spline), so the
#    iteration stops at the true minimum of the robust cost; duplicates dropped after stage 1, stage 2
#    only within 0.06 of the best cost.
# 5. soft selection: candidates averaged with weights exp(-(cost - best) / 0.01), cost = narrow robust matching cost
#    plus a saturating penalty for leaving the guide (LAM 1).
# 6. a wider (sigma 7.5) refinement is used when it agrees within ~0.05 px.
#    r15 = r14 made faster (cubic first stage, fewer iterations).
SGK = 0; MID = 1; TN = 0; SHS = (3.0, -3.0); PR = 0.06; EG = 1; ORD = 5
MODE = "guide+peaks"; LAM = 1.0; SAT = 1.0; NT = 2
YY, XX = np.mgrid[0:128, 0:128].astype(float); C = 63.5
GPASS = ((64, 5, 14., 24), (32, 9, 9., 12), (16, 9, 6., 6), (12, 7, 4., 4))
def _peak(I, J, w, m):
    I, J = I - I.mean((1, 2), keepdims=True), J - J.mean((1, 2), keepdims=True); c = sfft.fftshift(sfft.irfft2(np.conj(sfft.rfft2(I)) * sfft.rfft2(J), s=(w, w)), axes=(1, 2)); h = w // 2; m = min(m, h - 2); s = c[:, h - m:h + m + 1, h - m:h + m + 1]; k = s.reshape(len(s), -1).argmax(1); j, i = k // (2 * m + 1) + h - m, k % (2 * m + 1) + h - m; n = np.arange(len(s)); z = np.maximum(c, 1e-3 * c.max((1, 2), keepdims=True) + 1e-9); L = lambda a, b: np.log(z[n, a, b]); f = lambda a, b, d: np.clip(np.where(np.abs(a - 2 * b + d) > 1e-9, .5 * (a - d) / np.where(np.abs(a - 2 * b + d) > 1e-9, a - 2 * b + d, 1), 0), -.6, .6)
    return i - h + f(L(j, i - 1), L(j, i), L(j, i + 1)), j - h + f(L(j - 1, i), L(j, i), L(j + 1, i))
def _interp(U, n, d, Yc, Xc): g = lambda q: np.clip((q - C) / d + (n - 1) / 2, 0, n - 1); return map_coordinates(U, [g(Yc), g(Xc)], order=1, mode="nearest")
def _clean(U, V):
    r = []; foot = np.ones((3, 3)); foot[1, 1] = 0
    for Q in (U, V): m = median_filter(Q, footprint=foot, mode="nearest"); r.append((m, np.abs(Q - m) / (median_filter(np.abs(Q - m), footprint=foot, mode="nearest") + .1)))
    bad = np.hypot(r[0][1], r[1][1]) > 3; return np.where(bad, r[0][0], U), np.where(bad, r[1][0], V)
def _guide(A, B):
    prev = None
    for w, n, d, m in GPASS:
        p = C + (np.arange(n) - (n - 1) / 2) * d; lo = np.clip(np.round(p - w / 2 + .5).astype(int), 0, 128 - w); b0, b1 = lo.min(), lo.max() + w
        if prev is None: a, b = A[b0:b1, b0:b1], B[b0:b1, b0:b1]; fu = fv = None
        else:
            Yc, Xc = YY[b0:b1, b0:b1], XX[b0:b1, b0:b1]; fu = _interp(prev[0], *prev[2:], Yc, Xc); fv = _interp(prev[1], *prev[2:], Yc, Xc)
            a = map_coordinates(A, [Yc - fv / 2, Xc - fu / 2], order=1, mode="nearest"); b = map_coordinates(B, [Yc + fv / 2, Xc + fu / 2], order=1, mode="nearest")
        jj, ii = np.meshgrid(lo - b0, lo - b0, indexing="ij")
        P = np.stack([a[j:j + w, i:i + w] for j, i in zip(jj.ravel(), ii.ravel())]); Q = np.stack([b[j:j + w, i:i + w] for j, i in zip(jj.ravel(), ii.ravel())]); du, dv = _peak(P, Q, w, m)
        ci = (lo + w / 2 - .5).round().astype(int) - b0
        U = (fu[np.ix_(ci, ci)] if fu is not None else 0) + du.reshape(n, n); V = (fv[np.ix_(ci, ci)] if fv is not None else 0) + dv.reshape(n, n); U, V = _clean(U, V); prev = (U, V, n, d)
    Yc, Xc = YY[54:74, 54:74], XX[54:74, 54:74]; fu = _interp(prev[0], *prev[2:], Yc, Xc); fv = _interp(prev[1], *prev[2:], Yc, Xc)
    gy, gx = np.gradient(fu); hy, hx = np.gradient(fv)
    return np.array([fu.mean(), gx.mean() * 10, gy.mean() * 10, fv.mean(), hx.mean() * 10, hy.mean() * 10])

N = 48
_Y, _X = np.mgrid[:N, :N].astype(float); _x = (_X - 23.5) / 10; _y = (_Y - 23.5) / 10; _R2 = (_X - 23.5) ** 2 + (_Y - 23.5) ** 2
def _p3(l, m, r):
    d = l - 2 * m + r
    return 0.0 if d >= 0 else float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))
def _cands(A, B, s=8.0, R=8, k=2):
    w = np.exp(-_R2 / (2 * s * s)); a = (A - A.mean()) * w; b = B - B.mean()
    c = sfft.fftshift(sfft.ifft2(np.conj(sfft.fft2(a)) * sfft.fft2(b)).real); S = c[N // 2 - R:N // 2 + R + 1, N // 2 - R:N // 2 + R + 1]
    pk = (S == nd.maximum_filter(S, size=3)) & (S > 0.5 * S.max()); pk[[0, -1], :] = False; pk[:, [0, -1]] = False
    ii, jj = np.nonzero(pk); o = np.argsort(-S[ii, jj])[:k]
    out = [(j - R + _p3(S[i, j - 1], S[i, j], S[i, j + 1]), i - R + _p3(S[i - 1, j], S[i, j], S[i + 1, j])) for i, j in zip(ii[o], jj[o])]
    if not out: i, j = np.unravel_index(np.argmax(S), S.shape); out = [(float(j - R), float(i - R))]
    return out
def _pre(X): return X - nd.gaussian_filter(X, 6.0)
_ST = ((0.8, 6, 5.5), (0.0, 8, 5.5))
_E = slice(6, 42); _Yc, _Xc, _xc, _yc, _R2c = (q[_E, _E] for q in (_Y, _X, _x, _y, _R2))
def _ev(b, p, w0, sc, a, o=3):
    U = p[0] + p[1] * _xc + p[2] * _yc; V = p[3] + p[4] * _xc + p[5] * _yc
    bw = nd.map_coordinates(b, [_Yc + V, _Xc + U], order=o, mode='nearest', prefilter=False); r = bw - a
    return bw, r, float((w0 * np.log1p((r / (2 * sc)) ** 2)).sum())
def _wt(R2, s): return np.exp(-0.5 * (R2 / (SGK * s) ** 2) ** 2) if SGK > 0 else np.exp(-R2 / (2 * s * s))
def _lk(A, B, p, st=None, aff=True):
    ix = [0, 1, 2, 3, 4, 5] if aff else [0, 3]
    for sg, its, s in (st or _ST):
        a = nd.gaussian_filter(A, sg) if sg else A; b = nd.gaussian_filter(B, sg) if sg else B
        w0 = _wt(_R2c, s); ay, ax = np.gradient(a); ay, ax, a = ay[_E, _E], ax[_E, _E], a[_E, _E]; sc = np.sqrt((w0 * a * a).sum() / w0.sum()) + 1e-9
        o = 1 if sg >= 1 else (ORD if sg == 0 else 3); eg = EG and sg == 0
        if eg:
            d4 = lambda X, ax_: (8 * (np.roll(X, -1, ax_) - np.roll(X, 1, ax_)) - (np.roll(X, -2, ax_) - np.roll(X, 2, ax_))) / 12
            cbx = nd.spline_filter(d4(b, 1), o, mode='nearest'); cby = nd.spline_filter(d4(b, 0), o, mode='nearest')
        if o > 1: b = nd.spline_filter(b, o, mode='nearest')
        bw, r, c = _ev(b, p, w0, sc, a, o); mu = 1e-3; H = None
        for _ in range(its):
            if H is None:
                if eg:
                    U = p[0] + p[1] * _xc + p[2] * _yc; V = p[3] + p[4] * _xc + p[5] * _yc; cc = [_Yc + V, _Xc + U]
                    gx = nd.map_coordinates(cbx, cc, order=o, mode='nearest', prefilter=False); gy = nd.map_coordinates(cby, cc, order=o, mode='nearest', prefilter=False)
                else: by, bx = np.gradient(bw); gx = 0.5 * (ax + bx); gy = 0.5 * (ay + by)
                w = (w0 / (1 + (r / (2 * sc)) ** 2)).ravel()
                J = np.stack([gx, gx * _xc, gx * _yc, gy, gy * _xc, gy * _yc], -1).reshape(-1, 6)
                J = J[:, ix]; H = J.T @ (J * w[:, None]); H += np.eye(len(ix)) * (1e-4 * np.trace(H) + 1e-12); g6 = J.T @ (w * r.ravel())
            dp = np.zeros(6); dp[ix] = -np.linalg.solve(H + mu * np.diag(np.diag(H)), g6); dp[[0, 3]] = np.clip(dp[[0, 3]], -1, 1); dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -.5, .5)
            pn = p + dp; bn, rn, cn = _ev(b, pn, w0, sc, a, o)
            if cn < c:
                p, bw, r, c = pn, bn, rn, cn; mu = max(mu / 4, 1e-4); H = None
                if abs(dp[0]) + abs(dp[3]) < 1e-3: break
            else:
                mu *= 6
                if mu > 1e3: break
    return p
_W0 = _wt(_R2, 5.5); _W1 = np.exp(-_R2 / (2 * 9.0 ** 2)); TAU = 0.05; CS = 5.0; ST_T = 0.01; HPS = 6.0
def _cost(A, B, p, W):
    U = p[0] + p[1] * _xc + p[2] * _yc; V = p[3] + p[4] * _xc + p[5] * _yc; W = W[_E, _E]; A = A[_E, _E]
    bw = nd.map_coordinates(B, [_Yc + V, _Xc + U], order=ORD, mode='nearest'); r = bw - A
    sc = np.sqrt((W * (A * A)).sum() / W.sum()) + 1e-9
    return float((W * np.log1p((r / (2 * sc)) ** 2)).sum() / W.sum())
def _sat(d2): return d2 / (1 + d2 / SAT) if SAT > 0 else d2
def _one(A, B, g):
    st = [g.copy()]; cw = _cands(A, B); cn = _cands(A, B, CS, 9, 2); pk = []
    for u0, v0 in cw + cn:
        if all(np.hypot(u0 - q[0], v0 - q[1]) > 0.7 for q in pk): pk.append((u0, v0))
    mids = [((cn + cw)[0][0] + q[0]) / 2 for q in []]
    if MID and len(pk) >= 2: pk.append(((pk[0][0] + pk[1][0]) / 2, (pk[0][1] + pk[1][1]) / 2))
    st += [np.array([u0, 0, 0, v0, 0, 0], float) for u0, v0 in pk]
    for u0, v0 in ([pk[-1]] if MID and len(pk) >= 3 else []) + [cn[0]]:
        m = np.hypot(u0, v0)
        if m < 1.0: continue
        nx, ny = u0 / m, v0 / m
        for sh in SHS: st.append(np.array([u0, -sh * nx * ny, sh * nx * nx, v0, -sh * ny * ny, sh * nx * ny], float))
    best = None; pool = []; ts = [g.copy()] + [np.array([u0, 0, 0, v0, 0, 0], float) for u0, v0 in ([cw[0], cn[0]] if TN else [cw[0]])]
    if TN and np.hypot(cw[0][0] - cn[0][0], cw[0][1] - cn[0][1]) < 0.7: ts = ts[:2]
    ef = lambda p: 2 * _cost(A, B, p, _W0) + LAM * 0.05 * _sat((p[0] - g[0]) ** 2 + (p[3] - g[3]) ** 2)
    one = []
    for p0, aff in [(q, True) for q in st] + [(q * [1, 0, 0, 1, 0, 0], False) for q in ts]:
        p = _lk(A, B, p0, _ST[:1], aff)
        if any(np.abs(p - q).max() < 0.05 for e, q, f in one): continue
        one.append((ef(p), p, aff))
    e0 = min(e for e, q, f in one)
    for e, p, aff in one:
        if e > e0 + PR: continue
        p = _lk(A, B, p, _ST[1:], aff); e = ef(p)
        pool.append((e, p))
        if best is None or e < best[0] - 1e-9: best = (e, p)
    if ST_T > 0:
        ws = np.array([np.exp(-(e - best[0]) / ST_T) for e, q in pool]); P = np.array([q for e, q in pool])
        best = (best[0], (ws[:, None] * P).sum(0) / ws.sum())
    p = best[1]; q = _lk(A, B, p.copy(), ((0.0, 6, 7.5),), not np.all(p[[1, 2, 4, 5]] == 0)); d = np.hypot(q[0] - p[0], q[3] - p[3]); k = np.exp(-(d / TAU) ** 2)
    return np.array([k * q[0] + (1 - k) * p[0], k * q[3] + (1 - k) * p[3]])
def estimate(A, B, G):
    A = np.asarray(A, float) - G; B = np.asarray(B, float) - G
    A = A - nd.gaussian_filter(A, HPS); B = B - nd.gaussian_filter(B, HPS)
    g = _guide(A, B)
    r = _one(A[40:88, 40:88], B[40:88, 40:88], g)
    return float(r[0]), float(r[1])
