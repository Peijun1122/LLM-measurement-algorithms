# Ablation of r13: no centre/ring gate, full-window estimate only.
# r12 with a Gaussian gate instead of a Cauchy one: lam = exp(-|ring-centre|^2 / 2(D0^2 + noise)), so a clear centre/surround disagreement switches the surroundings off completely.
# r11 with the sigma-2 share of the contrast also raised for sparse patches: mix = max(1,800/N).
# r10 with up to 20000 events used (fewer subsampling changes under pushes) and a weaker sparse-centre prior (ns 10).
# r09 with an event-count-adaptive kernel: sigma = 0.55*max(1,(800/N)^0.25) for sparse patches (N is unchanged by pushes).
# r08 with a finer contrast kernel, sigma 0.55 px (after burst down-weighting the sharper kernel pays off).
# r07 plus burst down-weighting: an event following an event of the same polarity at the same place (<0.5 px, four half-pixel-shifted hash grids, so pushed non-integer data are treated alike) within 5 ms gets weight 0.3.
import numpy as np
import scipy.fft as sfft
T = 0.05
P = dict(cB=12, csig=3.0, cvmax=700., cdv=40., cM=9, cn=2000, cLp=96, fB=6, fsig=0.55, kmax=2.6, fmax=20000, R=2, n=64,
         c0=10.0, c1=16.0, f0=20.0, f1=32.0, cc0=12.0, cc1=18.0, newt=8, tol=0.01, D0=11.0, kap=4.0, ngrp=4, mode="full", alt=1, rep=6.0, mix=1.0, sig2=2.0, beta=-0.65, fw=0.3, ftau=0.005, mgam=1.0, gform=1, ngam=0.25, nref=800.0, ns=10.0, npow=2.0)
def _sel(t, m):
    n = len(t)
    if n <= m: return np.ones(n, bool)
    h = t * 1e7 * 0.6180339887; return (h - np.floor(h)) < m / n
def _pow(z, M):
    Pw = np.empty((M + 1, z.size), complex); Pw[0] = 1.0; Pw[1:] = np.cumprod(np.broadcast_to(z, (M, z.size)), axis=0); return Pw
def _taper(z, a, b):
    s = np.clip((np.abs(z) - a) / (b - a), 0, 1); return 0.5 + 0.5 * np.cos(np.pi * s)
def coarse(x, y, t, p, q, w=None):
    B, sig, vmax, dv, M, nmax, Lp = q["cB"], q["csig"], q["cvmax"], q["cdv"], q["cM"], q["cn"], q["cLp"]
    if w is not None:
        k = w > 0; x, y, t, p, w = x[k], y[k], t[k], p[k], w[k]
    k = _sel(t, nmax); x, y, t, p = x[k], y[k], t[k], p[k]; w = np.ones(len(x)) if w is None else w[k]
    db = T / B; kb = np.clip(((t + T / 2) / db).astype(int), 0, B - 1); g = kb * 2 + (p > 0)
    o = np.argsort(g, kind="stable"); x, y, g, w = x[o], y[o], g[o], w[o]; ed = np.concatenate(([0], np.cumsum(np.bincount(g, minlength=2 * B))))
    k0 = 2 * np.pi / Lp; Px = _pow(np.exp(-1j * k0 * x), M); Ex = np.concatenate((np.conj(Px[:0:-1]), Px), 0) * w; Ey = _pow(np.exp(-1j * k0 * y), M)
    mx = np.arange(-M, M + 1)[:, None]; ny = np.arange(M + 1)[None, :]; Gk = np.exp(-(k0 ** 2) * (mx ** 2 + ny ** 2) * sig ** 2) * np.where(ny == 0, 0.5, 1.0)
    us = np.arange(-vmax, vmax + 1e-9, dv); U, Vv = np.meshgrid(us, us, indexing="ij")
    F = np.zeros((B, 2, 2 * M + 1, M + 1), complex)
    for gi in range(2 * B):
        a, b = ed[gi], ed[gi + 1]
        if b > a: F[gi // 2, gi % 2] = Ex[:, a:b] @ Ey[:, a:b].T
    S = np.zeros((B - 1, Lp, Lp // 2 + 1), complex)
    for L in range(1, B): S[L - 1, mx[:, 0] % Lp, :M + 1] = (F[L:] * np.conj(F[:-L])).sum(axis=(0, 1)) * Gk
    Af = sfft.irfft2(S, s=(Lp, Lp)).reshape(B - 1, -1); J = np.zeros(U.shape)
    for L in range(1, B):
        a = U * (L * db); b = Vv * (L * db); i0 = np.floor(a); j0 = np.floor(b); fa = a - i0; fb = b - j0; i0 = i0.astype(int) % Lp; j0 = j0.astype(int) % Lp; i1 = (i0 + 1) % Lp; j1 = (j0 + 1) % Lp; Q = Af[L - 1]
        J += (Q[i0 * Lp + j0] * (1 - fa) + Q[i1 * Lp + j0] * fa) * (1 - fb) + (Q[i0 * Lp + j1] * (1 - fa) + Q[i1 * Lp + j1] * fa) * fb
    i, j = np.unravel_index(np.argmax(J), J.shape); u, v = us[i], us[j]
    if 0 < i < len(us) - 1 and 0 < j < len(us) - 1:
        c = J[i - 1:i + 2, j - 1:j + 2]; gx = (c[2, 1] - c[0, 1]) / 2; gy = (c[1, 2] - c[1, 0]) / 2
        hxx = c[2, 1] - 2 * c[1, 1] + c[0, 1]; hyy = c[1, 2] - 2 * c[1, 1] + c[1, 0]; hxy = (c[2, 2] - c[2, 0] - c[0, 2] + c[0, 0]) / 4
        Hm = np.array([[hxx, hxy], [hxy, hyy]])
        if np.all(np.linalg.eigvalsh(Hm) < 0):
            s = np.clip(-np.linalg.solve(Hm, [gx, gy]), -1, 1); u += s[0] * dv; v += s[1] * dv
    return np.array([u, v])
class Fine:
    def __init__(s, q, n):
        s.q = q; s.n = n; B = q["fB"]; s.B = B; s.db = T / B
        ky = 2 * np.pi * np.fft.fftfreq(n)[:, None] * np.ones((1, n // 2 + 1)); kx = 2 * np.pi * np.fft.rfftfreq(n)[None, :] * np.ones((n, 1))
        keep = (kx ** 2 + ky ** 2 <= q["kmax"] ** 2).ravel(); s.keep = np.where(keep)[0]
        kx = kx.ravel()[keep]; ky = ky.ravel()[keep]; wgt = np.where(kx == 0, 1.0, 2.0) * (1 + q["mix"] * np.exp(-(q["sig2"] ** 2 - q["fsig"] ** 2) * (kx ** 2 + ky ** 2))); s.kx, s.ky = kx, ky
        s.K = np.stack([kx * wgt, ky * wgt], 1); s.K2 = np.stack([kx * kx * wgt, kx * ky * wgt, ky * ky * wgt], 1); s.W0 = wgt
        s.tk = (np.arange(B) + 0.5) * s.db - T / 2; s.TK = np.stack([s.tk ** j for j in range(5 if q['beta'] else 3)]); s.bb = q['beta'] / (T / 2) ** 2
    def images(s, x, y, t, p, wl, pilot, ngrp):
        """exact Gaussian splat of events warped by pilot; layers [slice, comp, group, pol]; returns kept rfft2 coefficients (B, nc, G, 2, nk)"""
        n, B, R, sig = s.n, s.B, s.q["R"], s.q["fsig"]; nc = len(wl); nb = n + 2 * R
        use = wl[0] > 0
        for w in wl[1:]: use = use | (w > 0)
        if not use.all(): x, y, t, p = x[use], y[use], t[use], p[use]; wl = [w[use] for w in wl]
        X = x - pilot[0] * t; Y = y - pilot[1] * t
        lay = np.clip(((t + T / 2) / s.db).astype(np.int64), 0, B - 1) * (nc * ngrp * 2) + (p > 0)
        if ngrp > 1:
            bx = np.floor((X + 64) / 4).astype(np.int64); by = np.floor((Y + 64) / 4).astype(np.int64); lay = lay + (((bx * 73856093) ^ (by * 19349663)) % 1000003 % ngrp) * 2
        a = X + n / 2; b = Y + n / 2; ia = np.floor(a); ib = np.floor(b); fa = a - ia; fb = b - ib
        base = np.clip(ib.astype(np.int64), 0, n - 1) * nb + np.clip(ia.astype(np.int64), 0, n - 1) + R * nb + R
        off = np.arange(-R + 1, R + 1); o2 = (off[:, None] * nb + off[None, :]).ravel(); c = -0.5 / sig ** 2
        gx = np.exp(c * (off[None, :] - fa[:, None]) ** 2); gy = np.exp(c * (off[None, :] - fb[:, None]) ** 2)
        val = (gy[:, :, None] * gx[:, None, :]).reshape(len(x), -1)
        nl = B * nc * ngrp * 2; idx = []; vv = []
        for ci, w in enumerate(wl):
            ok = np.nonzero(w > 0)[0]
            idx.append(((lay[ok] + ci * ngrp * 2) * (nb * nb) + base[ok])[:, None] + o2[None, :]); vv.append(val[ok] * w[ok][:, None])
        I = np.bincount(np.concatenate(idx).ravel(), np.concatenate(vv).ravel(), nl * nb * nb).reshape(nl, nb, nb)
        I[:, R:2 * R] += I[:, n + R:]; I[:, n:n + R] += I[:, :R]; I[:, :, R:2 * R] += I[:, :, n + R:]; I[:, :, n:n + R] += I[:, :, :R]
        S = sfft.rfft2(I[:, R:R + n, R:R + n]).reshape(nl, -1)[:, s.keep]
        return S.reshape(B, nc, ngrp, 2, -1)
    def moments(s, S, du):
        ph = np.exp(1j * np.outer(s.tk, s.kx * du[0] + s.ky * du[1]))
        Sk = S * ph.reshape((s.B,) + (1,) * (S.ndim - 2) + (-1,))
        return (s.TK @ Sk.reshape(s.B, -1)).reshape((len(s.TK),) + S.shape[1:])
    def gh_from(s, Mo):
        Z, Zt, Ztt = Mo[:3]; cz = np.conj(Z); a1 = -np.imag(cz * Zt); c2 = np.abs(Zt) ** 2 - np.real(cz * Ztt)
        if len(Mo) == 5:
            Z3, Z4 = Mo[3], Mo[4]; b = s.bb
            a1 = a1 + b * 0.25 * (2 * np.real(1j * Z3 * cz) - 6 * np.real(1j * Ztt * np.conj(Zt)))
            c2 = c2 + b * 0.25 * (-2 * np.real(Z4 * cz) + 8 * np.real(Z3 * np.conj(Zt)) - 6 * np.abs(Ztt) ** 2)
        a1 = a1.sum(-2); c2 = c2.sum(-2)
        g = 2 * (a1 @ s.K); h = 2 * (c2 @ s.K2)
        return g, np.stack([np.stack([h[..., 0], h[..., 1]], -1), np.stack([h[..., 1], h[..., 2]], -1)], -2)
    def Jval(s, Z): return float(np.sum((np.abs(Z) ** 2).sum(-2) * s.W0))
    def step(s, g, H):
        lam, Vec = np.linalg.eigh(H); lam = -np.maximum(np.abs(lam), 1e-9 * np.abs(lam).max() + 1e-300)
        st = -(Vec @ ((Vec.T @ g) / lam)); nr = np.hypot(*st); cap = 0.5 * s.q["fsig"] / (T / 2)
        if nr > cap: st *= cap / nr
        return st, nr
    def newton(s, S1, du=None):
        du = np.zeros(2) if du is None else du.copy()
        for it in range(s.q["newt"]):
            g, H = s.gh_from(s.moments(S1, du)); st, nr = s.step(g, H); du = du + st
            if nr < s.q["tol"]: break
        return du
    HALVES = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
    def noise(s, Mo):
        """Mo: moments (3, G, 2, nk) at the optimum; variance per component of the full estimate from one-step half-sample estimates"""
        G = Mo.shape[1]
        if G < 2: return 0.0
        pairs = [((0,), (1,))] if G == 2 else s.HALVES; vs = []
        for A, Bc in pairs:
            r = []
            for half in (A, Bc):
                g, H = s.gh_from(Mo[:, list(half)].sum(1)); st, _ = s.step(g, H); r.append(st)
            vs.append(np.sum((r[0] - r[1]) ** 2) / 8)
        return float(np.mean(vs))
    def halfJ(s, Mo):
        prs = s.HALVES if Mo.shape[1] == 4 else [((0,), (1,))]
        return [s.Jval(Mo[0, list(h)].sum(0)) for pr in prs for h in pr]
def estimate(x, y, t, p, **kw):
    if len(t) < 10: return 0.0, 0.0
    q = dict(P); q.update(kw)
    k = _sel(t, q["fmax"]); x, y, t, p = x[k], y[k], t[k], p[k]
    ew = np.ones(len(t))
    if q["fw"] < 1:
        fol = np.zeros(len(t), bool)
        for ox, oy in ((0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5)):
            key = (np.floor(y + 64.25 + oy).astype(np.int64) * 4096 + np.floor(x + 64.25 + ox).astype(np.int64)) * 2 + (p > 0)
            o = np.lexsort((t, key)); ks = key[o]; ts = t[o]; xs = x[o]; ys = y[o]
            f = (ks[1:] == ks[:-1]) & (np.diff(ts) < q["ftau"]) & (np.abs(np.diff(xs)) < 0.5) & (np.abs(np.diff(ys)) < 0.5)
            fol[o[1:][f]] = True
        ew[fol] = q["fw"]
    if q["ngam"] > 0: q["fsig"] = q["fsig"] * max(1.0, (q["nref"] / max(len(t), 1)) ** q["ngam"])
    if q["mgam"] > 0: q["mix"] = q["mix"] * max(1.0, (q["nref"] / max(len(t), 1)) ** q["mgam"])
    F = Fine(q, 64); Fc = Fine(q, int(2 * q["c1"]) + 8); G = q["ngrp"]
    Wc = lambda X, Y: _taper(X, q["c0"], q["c1"]) * _taper(Y, q["c0"], q["c1"]) * ew
    Wf = lambda X, Y: _taper(X, q["f0"], q["f1"]) * _taper(Y, q["f0"], q["f1"]) * ew
    w = coarse(x, y, t, p, q)
    for it in range(3):  # full-window estimate; centre layers with 4 block groups, ring layers without
        X = x - w[0] * t; Y = y - w[1] * t; wc0 = Wc(X, Y)
        Sc0 = F.images(x, y, t, p, [wc0], w, G)[:, 0]; Sr0 = F.images(x, y, t, p, [Wf(X, Y) - wc0], w, 1)[:, 0, 0]
        du = F.newton(Sc0.sum(1) + Sr0); w = w + du
        if np.hypot(*du) < q["rep"]: break
    if q["mode"] == "full": return float(w[0]), float(w[1])
    pil = w - du
    dr = F.newton(Sr0, du); wr = pil + dr; sr = 0.0
    dc = F.newton(Sc0.sum(1), du); wc = pil + dc; Ma = F.moments(Sc0, dc); Fn = F
    def centre(st):
        wc = st.copy()
        for it in range(3):
            Sc = Fc.images(x, y, t, p, [Wc(x - wc[0] * t, y - wc[1] * t)], wc, G)[:, 0]
            d = Fc.newton(Sc.sum(1)); wc = wc + d
            if np.hypot(*d) < q["rep"]: break
        return wc, Fc.moments(Sc, d)
    if q["alt"]:
        pc = coarse(x, y, t, p, q, _taper(X, q["cc0"], q["cc1"]) * _taper(Y, q["cc0"], q["cc1"]))
        if np.hypot(*(pc - wc)) > 10:
            wa, Ma = centre(wc); wb, Mb = centre(pc); wc = wa; Fn = Fc
            if np.hypot(*(wb - wa)) > 5:
                ja, jb = Fc.halfJ(Ma), Fc.halfJ(Mb)
                if all(b > a for a, b in zip(ja, jb)): wc, Ma = wb, Mb
    if Fn is F and np.hypot(*(dc - du)) > q["rep"]: wc, Ma = centre(wc); Fn = Fc
    sc = Fn.noise(Ma) + (q["ns"] * (100.0 / (np.sum(Wc(x - w[0] * t, y - w[1] * t)) + 1.0)) ** q["npow"]) ** 2
    if q["mode"] == "centre": return float(wc[0]), float(wc[1])
    D2 = np.sum((wr - wc) ** 2); rr = D2 / (q["D0"] ** 2 + q["kap"] * 2 * (sc + sr)); lam = 1.0 / (1.0 + rr) if q["gform"] == 0 else np.exp(-0.5 * rr * q["gform"])
    o = wc + lam * (w - wc)
    return float(o[0]), float(o[1])
