import numpy as np
from scipy import ndimage as nd
# idea: r09 + forward-backward average: after the forward answer u, B is resampled around u and used as the template,
# A is warped onto it (affine LK with the inverse gradient start, same base window and Lepski widening); the backward answer u - w
# is averaged with the forward one. Two estimates anchored on the particles of each image: less noise.
N = 128; C = 63.5
Yf, Xf = np.mgrid[:N, :N].astype(float)
SM = 0.45; SW = 5.0; CS = 6.0; K = 6; REL = 0.2
SCOST = 5.0; KAP = 2.0; WIDE = [8.0, 12.0]
GF = 1.0; S2 = 12.0; CW = 12.0; KW = 3; DD = 1.0
TOL = 0.0001; Z0 = 0; SOFT = 0.0; HP = 4.0; CST = 1; WTOL = 0.001; BAT = 1; PRUNE = 0.3; PIT = 4; QUAD = 0; NCC = 0; CF = 1; CFB = 1.5; CFS = 6.0; CFI = 8; CST2 = 2; WST = 1; ENS = 0.0; TAPER = 0; CF2B = 0.0; MAXD = 12.0; BWD = 0.5; CMAX = 9.0; TB = 13.0; TW = 4.0; TMAXS = 7.0; SEMAX = 0.15; BASES = [7.0, 9.0]
_G = {}
def grid(s):
    h = int(3 * s) + 2
    if h not in _G:
        sl = slice(64 - h, 64 + h); Y, X = Yf[sl, sl], Xf[sl, sl]; x = (X - C) / 10; y = (Y - C) / 10; R2 = (X - C) ** 2 + (Y - C) ** 2
        P3 = np.stack([np.ones(x.size), x.ravel(), y.ravel()]); PP = (P3[:, None, :] * P3[None, :, :]).reshape(9, -1)
        _G[h] = (sl, Y, X, x, y, R2, P3, PP)
    return _G[h]

def taper(X, Y, s):
    if not TAPER or s > TMAXS: return 1.0
    t = lambda q: np.clip((TB - np.abs(q - C)) / TW, 0, 1) ** 2 * (3 - 2 * np.clip((TB - np.abs(q - C)) / TW, 0, 1))
    return t(X) * t(Y)

def pre(I, G):
    h = I - GF * G
    h = h - nd.gaussian_filter(h, HP)
    return nd.gaussian_filter(h, SM) if SM > 0 else h

def p3(l, m, r):
    d = l - 2 * m + r
    return 0.0 if d >= 0 else float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))

def cands(a, fb, s, k, R=12, fb2=None):
    w = np.exp(-((Yf - C) ** 2 + (Xf - C) ** 2) / (2 * s * s))
    aw = (a - (a * w).sum() / w.sum()) * w
    c = np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(aw)) * fb, s=(N, N)))
    if NCC:
        e = np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(w / w.sum())) * fb2, s=(N, N)))
        c = c / np.sqrt(np.maximum(e, 1e-9 * e.max()))
    S = c[64 - R:64 + R + 1, 64 - R:64 + R + 1]
    pk = (S == nd.maximum_filter(S, size=3)) & (S > REL * S.max()); pk[[0, -1], :] = False; pk[:, [0, -1]] = False
    ii, jj = np.nonzero(pk); o = np.argsort(-S[ii, jj])[:k]; out = []
    for i, j in zip(ii[o], jj[o]):
        out.append((j - R + p3(S[i, j - 1], S[i, j], S[i, j + 1]), i - R + p3(S[i - 1, j], S[i, j], S[i + 1, j])))
    return out

def lk(a, cb, p, s, its=15, tol=None, st=1, cg=None):
    tol = TOL if tol is None else tol
    sl, Y, X, x, y, R2, P3, PP = grid(s); a = a[sl, sl]
    ay, ax = np.gradient(a)
    if st > 1:
        Y, X, x, y, R2, a, ax, ay = (q[::st, ::st] for q in (Y, X, x, y, R2, a, ax, ay))
        P3 = np.stack([np.ones(x.size), x.ravel(), y.ravel()]); PP = (P3[:, None, :] * P3[None, :, :]).reshape(9, -1)
    w0 = np.exp(-R2 / (2 * s * s)) * taper(X, Y, s); sw0 = w0.sum()
    for _ in range(its):
        U = p[0] + p[1] * x + p[2] * y; V = p[3] + p[4] * x + p[5] * y
        bw = nd.map_coordinates(cb, [Y + V, X + U], order=3, mode='nearest', prefilter=False)
        if st > 1:
            by = nd.map_coordinates(cg[0], [Y + V, X + U], order=3, mode='nearest', prefilter=False); bx = nd.map_coordinates(cg[1], [Y + V, X + U], order=3, mode='nearest', prefilter=False)
        else:
            by, bx = np.gradient(bw)
        gx = (0.5 * (ax + bx)).ravel(); gy = (0.5 * (ay + by)).ravel(); r = (bw - a).ravel()
        w0r = w0.ravel(); sc = np.sqrt((w0r * r * r).sum() / sw0) + 1e-9
        w = w0r / (1 + (r / (3 * sc)) ** 2)
        wgx = w * gx; wgy = w * gy
        M = PP @ np.stack([wgx * gx, wgx * gy, wgy * gy], 1)
        Hm = np.block([[M[:, 0].reshape(3, 3), M[:, 1].reshape(3, 3)], [M[:, 1].reshape(3, 3), M[:, 2].reshape(3, 3)]])
        Hm += np.eye(6) * (1e-4 * np.trace(Hm) + 1e-12)
        g = (P3 @ np.stack([wgx * r, wgy * r], 1)).T.ravel()
        dp = -np.linalg.solve(Hm, g)
        dp[[0, 3]] = np.clip(dp[[0, 3]], -1, 1); dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -.5, .5)
        p = p + dp
        if abs(dp[0]) + abs(dp[3]) < tol: break
    Hi = np.linalg.inv(Hm); Q = P3 * (w * r)[None]; Jt = np.concatenate([Q * gx[None], Q * gy[None]]); cov = Hi @ (Jt @ Jt.T) @ Hi
    return p, np.sqrt(cov[0, 0] + cov[3, 3])

_Q = {}
def lkq(a, cb, p, s, its=15, tol=1e-4):
    # robust LK with a quadratic displacement field (6 terms per component); p = 12 params [u-coefs, v-coefs]
    sl, Y, X, x, y, R2 = grid(s)[:6]; a = a[sl, sl]
    if s not in _Q:
        Bm = np.stack([np.ones(x.size), x.ravel(), y.ravel(), x.ravel() ** 2, (x * y).ravel(), y.ravel() ** 2]); _Q[s] = Bm
    Bm = _Q[s]
    w0 = np.exp(-R2 / (2 * s * s)).ravel(); ay, ax = np.gradient(a); ax = ax.ravel(); ay = ay.ravel(); ar = a.ravel(); sw0 = w0.sum()
    for _ in range(its):
        U = (p[:6] @ Bm).reshape(x.shape); V = (p[6:] @ Bm).reshape(x.shape)
        bw = nd.map_coordinates(cb, [Y + V, X + U], order=3, mode='nearest', prefilter=False)
        by, bx = np.gradient(bw); gx = 0.5 * (ax + bx.ravel()); gy = 0.5 * (ay + by.ravel()); r = bw.ravel() - ar
        sc = np.sqrt((w0 * r * r).sum() / sw0) + 1e-9
        w = w0 / (1 + (r / (3 * sc)) ** 2)
        J = np.concatenate([Bm * gx, Bm * gy])
        Hm = (J * w) @ J.T; Hm += np.eye(12) * (1e-4 * np.trace(Hm) + 1e-12)
        dp = -np.linalg.solve(Hm, J @ (w * r))
        dp[[0, 6]] = np.clip(dp[[0, 6]], -1, 1)
        p = p + dp
        if abs(dp[0]) + abs(dp[6]) < tol: break
    Hi = np.linalg.inv(Hm); Jt = J * (w * r)[None]; cov = Hi @ (Jt @ Jt.T) @ Hi
    return p, np.sqrt(cov[0, 0] + cov[6, 6])

def lkb(a, cb, Ps, s, its=15, tol=1e-4, st=1):
    # batched robust affine LK for several starts at once (st = pixel stride, for blurred images)
    sl, Y, X, x, y, R2, P3, PP = grid(s); a = a[sl, sl]; n = len(Ps); Ps = np.array(Ps, float)
    ay, ax = np.gradient(a)
    if st > 1:
        Y, X, x, y, R2, a, ax, ay = (q[::st, ::st] for q in (Y, X, x, y, R2, a, ax, ay))
        P3 = np.stack([np.ones(x.size), x.ravel(), y.ravel()]); PP = (P3[:, None, :] * P3[None, :, :]).reshape(9, -1)
    w0 = (np.exp(-R2 / (2 * s * s)) * taper(X, Y, s)).ravel(); ax = ax.ravel(); ay = ay.ravel(); ar = a.ravel(); sw0 = w0.sum()
    dead = np.zeros(n, bool); act = np.ones(n, bool); Hm = np.zeros((n, 6, 6)); se = np.zeros(n)
    for _ in range(its):
        idx = np.nonzero(act)[0]
        if not len(idx): break
        P = Ps[idx]
        U = P[:, 0, None, None] + P[:, 1, None, None] * x + P[:, 2, None, None] * y
        V = P[:, 3, None, None] + P[:, 4, None, None] * x + P[:, 5, None, None] * y
        bw = nd.map_coordinates(cb, [Y + V, X + U], order=3, mode='nearest', prefilter=False)
        by, bx = np.gradient(bw, st, axis=(1, 2)) if st > 1 else np.gradient(bw, axis=(1, 2))
        k = len(idx); gx = 0.5 * (ax + bx.reshape(k, -1)); gy = 0.5 * (ay + by.reshape(k, -1)); r = bw.reshape(k, -1) - ar
        sc = np.sqrt((w0 * r * r).sum(1) / sw0) + 1e-9
        w = w0 / (1 + (r / (3 * sc[:, None])) ** 2)
        wgx = w * gx; wgy = w * gy
        M = np.einsum('pn,kn->kp', PP, wgx * gx), np.einsum('pn,kn->kp', PP, wgx * gy), np.einsum('pn,kn->kp', PP, wgy * gy)
        H = np.zeros((k, 6, 6)); H[:, :3, :3] = M[0].reshape(k, 3, 3); H[:, :3, 3:] = M[1].reshape(k, 3, 3); H[:, 3:, :3] = M[1].reshape(k, 3, 3); H[:, 3:, 3:] = M[2].reshape(k, 3, 3)
        H += np.eye(6)[None] * (1e-4 * np.trace(H, axis1=1, axis2=2)[:, None, None] + 1e-12)
        g = np.concatenate([np.einsum('pn,kn->kp', P3, wgx * r), np.einsum('pn,kn->kp', P3, wgy * r)], 1)
        dp = -np.linalg.solve(H, g[..., None])[..., 0]
        dp[:, [0, 3]] = np.clip(dp[:, [0, 3]], -1, 1); dp[:, [1, 2, 4, 5]] = np.clip(dp[:, [1, 2, 4, 5]], -.5, .5)
        Ps[idx] = P + dp; Hm[idx] = H
        act[idx[np.abs(dp[:, 0]) + np.abs(dp[:, 3]) < tol]] = False
        if _ == PIT and PRUNE > 0:
            q = (w0 * r * r).sum(1) / ((w0 * (ar * ar + bw.reshape(k, -1) ** 2)).sum(1) + 1e-9)
            drop = q > max(q.min() + PRUNE, 0.5); act[idx[drop]] = False; dead[idx[drop]] = True
    return Ps[~dead]

def cost(a, cb, p, s, st=1):
    sl, Y, X, x, y, R2 = grid(s)[:6]; a = a[sl, sl]
    if st > 1: a, Y, X, x, y, R2 = (q[::st, ::st] for q in (a, Y, X, x, y, R2))
    W = np.exp(-R2 / (2 * s * s)) * taper(X, Y, s)
    U = p[0] + p[1] * x + p[2] * y; V = p[3] + p[4] * x + p[5] * y
    bw = nd.map_coordinates(cb, [Y + V, X + U], order=3, mode='nearest', prefilter=False)
    return (W * (bw - a) ** 2).sum() / ((W * (a * a + bw * bw)).sum() + 1e-9)

def final(a, cb, p, se, sb, cg):
    acc = [(p[[0, 3]], se)]; out = p[[0, 3]].copy()
    for s in WIDE:
        if s <= sb: continue
        q, sq = lk(a, cb, p.copy(), s, tol=WTOL, st=WST, cg=cg)
        t = q[[0, 3]]
        z = max(np.sum((t - tj) ** 2) / (KAP * KAP * sj * sj + 1e-12) for tj, sj in acc)
        k = np.exp(-z)
        out = k * t + (1 - k) * out
        if k < 0.5: break
        acc.append((t, sq)); p = q
    return out

def estimate(A, B, G):
    A = np.asarray(A, float); B = np.asarray(B, float); G = np.asarray(G, float)
    a = pre(A, G); b = pre(B, G)
    cb = nd.spline_filter(b, 3, mode='nearest')
    if WST > 1:
        gy_, gx_ = np.gradient(b); cg = (nd.spline_filter(gy_, 3, mode='nearest'), nd.spline_filter(gx_, 3, mode='nearest'))
    else: cg = None
    fb = np.fft.rfft2(b - b.mean())
    fb2 = np.fft.rfft2((b - b.mean()) ** 2) if NCC else None
    cs = cands(a, fb, CS, K, fb2=fb2)
    if CW > 0: cs += cands(a, fb, CW, KW, fb2=fb2)
    if Z0: cs.append((0.0, 0.0))
    cu = []
    for u in cs:
        if all(abs(u[0] - q[0]) + abs(u[1] - q[1]) > DD for q in cu): cu.append(u)
    sols = []
    st0 = [[u0[0], 0, 0, u0[1], 0, 0] for u0 in cu]
    if CF:
        if CF2B > 0:
            ab = nd.gaussian_filter(a, CF2B); cbb = nd.spline_filter(nd.gaussian_filter(b, CF2B), 3, mode='nearest')
            st0 = [list(p) for p in lkb(ab, cbb, st0, CFS + 2, its=CFI, tol=2e-2, st=2)]
            st0 = [p for i, p in enumerate(st0) if all(abs(p[0] - q[0]) + abs(p[3] - q[3]) > 0.3 for q in st0[:i])]
        ab = nd.gaussian_filter(a, CFB); cbb = nd.spline_filter(nd.gaussian_filter(b, CFB), 3, mode='nearest')
        Pc = lkb(ab, cbb, st0, CFS, its=CFI, tol=1e-2, st=CST2)
        Pc = [p for i, p in enumerate(Pc) if all(abs(p[0] - q[0]) + abs(p[3] - q[3]) > 0.3 for q in Pc[:i])]
        st0 = (st0 + [list(p) for p in Pc]) if CF == 2 else [list(p) for p in Pc]
    keep = None
    for sb in [SW] + BASES:
        sols = []
        Ps = lkb(a, cb, st0, sb, tol=TOL)
        for p in Ps:
            if max(abs(p[0]), abs(p[3])) > MAXD: continue
            c1 = cost(a, cb, p, max(SCOST, sb)); e = c1 + (cost(a, cb, p, S2, CST) if S2 > 0 else 0)
            sols.append((e, p, 0, c1))
        if not sols: continue
        sols.sort(key=lambda t: t[0]); p, se = lk(a, cb, sols[0][1], sb, 3); sols[0] = (sols[0][0], p, se, sols[0][3])
        keep = (sols, sb)
        if se < SEMAX and sols[0][3] < CMAX: break
    if keep is None: return 0.0, 0.0
    sols, sb = keep; sols = [q[:3] for q in sols]
    sols.sort(key=lambda t: t[0])
    e0, p, se = sols[0]
    out = final(a, cb, p, se, sb, cg)
    if BWD:
        bs = nd.map_coordinates(cb, [Yf + out[1], Xf + out[0]], order=3, mode='nearest', prefilter=False)
        ca = nd.spline_filter(a, 3, mode='nearest')
        q0 = np.array([0, -p[1], -p[2], 0, -p[4], -p[5]], float)
        q, sq = lk(bs, ca, q0, sb)
        w = final(bs, ca, q, sq, sb, None)
        out = (1 - BWD) * out + BWD * (out - w)
    if ENS:
        sc = ENS * np.percentile(np.abs(a), 99) + 1e-9
        a2 = sc * np.arcsinh(a / sc); b2 = sc * np.arcsinh(b / sc); cb2 = nd.spline_filter(b2, 3, mode='nearest')
        p2, se2 = lk(a2, cb2, p.copy(), sb)
        out = 0.5 * (out + final(a2, cb2, p2, se2, sb, None))
    if SOFT > 0 and len(sols) > 1:
        wsum = 1.0; acc_o = out.copy()
        for e, q, _ in sols[1:]:
            wq = np.exp(-(e - e0) / SOFT)
            if wq > 1e-3 and np.hypot(q[0] - sols[0][1][0], q[3] - sols[0][1][3]) > 0.3:
                acc_o = acc_o + wq * q[[0, 3]]; wsum += wq
        out = acc_o / wsum
    return float(out[0]), float(out[1])
