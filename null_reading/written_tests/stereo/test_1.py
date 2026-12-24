"""Error test for stereo disparity programs.
A mismatch, a fattened edge or a constant offset does not vanish when the disparity is shifted to zero: there is no balanced state, so the test is a SUBSTITUTION.
Geometry: LW column 136 is the point, its match is RW column 136 - d. Moving the crop of RW by k whole columns gives d + k exactly, without resampling.
Material: a disparity map of the scene is estimated here, moved by a random amount, and the left image is carried through that map (nearest surface wins); what only the right
camera sees is filled with the real right image, and the real difference between the cameras is put back after it has been displaced. The disparity of the new pair is the map
by construction, right or wrong as the map may be for the original scene; an error of the map only changes how well the difficulty is matched."""
import hashlib
import numpy as np
from scipy import ndimage as ndi

C, N, H = 136, 209, 65
DMIN, DMAX = -3, 66
_cache = {}
PP = [.06, 1.2]


def _pair(r, LW, RW):
    q = {k: v for k, v in r.items()}
    q["LW"], q["RW"], q["L"], q["R"] = LW, RW, LW[:, 104:169].copy(), RW[:, 40:169].copy()
    return q


def _moved(RW, k):
    """the right wide image whose column c is column c + k of RW; columns outside the sensor part repeat by reflection (never inside R for |k| <= 40)"""
    c = np.arange(N) + k; c = np.abs(c); c = np.where(c > N - 1, 2 * (N - 1) - c, c)
    return RW[:, c]


def _shift(r, k):
    return _pair(r, r["LW"].copy(), _moved(r["RW"], int(k)))


def _pick(g, lo, hi, rng, a=1., b=59.):
    """whole number with lo <= |k| <= hi that keeps guess + k inside [a, b]"""
    ks = [k for k in range(-hi, hi + 1) if lo <= abs(k) and a <= g + k <= b]
    return int(rng.choice(ks)) if ks else (lo if g < 30 else -lo)


# ---------------------------------------------------------------- disparity map of the scene (semi-global matching)
def _census(I, eps):
    """three-valued: darker, equal within the noise, brighter; a surface without texture then has no preference and takes the disparity of its surroundings"""
    P = np.pad(I, 3, mode="reflect")
    q = [P[3 + j:3 + j + H, 3 + i:3 + i + N] - I for j in range(-2, 3) for i in range(-3, 4) if i or j]
    return np.stack([(v > eps).astype(np.int8) - (v < -eps) for v in q])


def _noise(I):
    """noise of the camera: lower quarter of the local spread of a second difference across the row and the column"""
    v = (I[1:, 1:] - I[1:, :-1] - I[:-1, 1:] + I[:-1, :-1]) / 2
    return float(np.sqrt(max(np.quantile(ndi.uniform_filter(v * v, 7), .25), 0)))


def _aggregate(cost, P1, P2):
    def path(vol):                                      # vol: steps x lines x d
        out = np.empty_like(vol); out[0] = vol[0]; p = vol[0]
        for t in range(1, len(vol)):
            m = p.min(1, keepdims=True); q = np.minimum(p, m + P2)
            q[:, 1:] = np.minimum(q[:, 1:], p[:, :-1] + P1); q[:, :-1] = np.minimum(q[:, :-1], p[:, 1:] + P1)
            p = vol[t] + q - m; out[t] = p
        return out

    def diag(vol, s):                                   # going down the rows, moving s columns per row
        out = np.empty_like(vol); out[0] = vol[0]; p = vol[0]
        for t in range(1, len(vol)):
            p = np.roll(p, s, axis=0); p[0 if s > 0 else -1] = 0
            m = p.min(1, keepdims=True); q = np.minimum(p, m + P2)
            q[:, 1:] = np.minimum(q[:, 1:], p[:, :-1] + P1); q[:, :-1] = np.minimum(q[:, :-1], p[:, 1:] + P1)
            p = vol[t] + q - m; out[t] = p
        return out
    T = cost.transpose(1, 0, 2)
    S = path(cost) + path(cost[::-1])[::-1] + path(T).transpose(1, 0, 2) + path(T[::-1])[::-1].transpose(1, 0, 2)
    for s in (1, -1): S += diag(cost, s) + diag(cost[::-1], s)[::-1]
    return S


def _map(LW, RW):
    key = hashlib.md5(LW.tobytes() + RW.tobytes()).hexdigest()
    if key in _cache: return _cache[key]
    ds = np.arange(DMIN, DMAX + 1); nd = len(ds)
    noise = max(.6, (_noise(LW) + _noise(RW)) / 2); a, b = _census(LW, 2 * noise), _census(RW, 2 * noise)
    la, lb = LW - ndi.gaussian_filter(LW, 6), RW - ndi.gaussian_filter(RW, 6)
    cost = np.full((H, N, nd), .5, np.float32)
    for i, d in enumerate(ds):
        lo, hi = max(0, d), min(N, N + d); x = slice(lo, hi); y = slice(lo - d, hi - d)
        c = .6 * np.minimum(np.abs(a[:, :, x] - b[:, :, y]).mean(0), 1) + .4 * np.clip((np.abs(la[:, x] - lb[:, y]) - 2 * noise) / (10 * noise), 0, 1)
        cost[:, x, i] = ndi.uniform_filter(c, 3, mode="nearest")
    S = _aggregate(cost, PP[0], PP[1])
    k = S.argmin(2); kk = np.clip(k, 1, nd - 2); I, J = np.mgrid[:H, :N]
    s0, s1, s2 = S[I, J, kk - 1], S[I, J, kk], S[I, J, kk + 1]
    D = ds[kk] + np.clip(.5 * (s0 - s2) / (s0 - 2 * s1 + s2 + 1e-9), -.5, .5)
    # right view from the same volume, left-right check
    Sr = np.full((H, N, nd), np.inf, np.float32)
    for i, d in enumerate(ds):
        lo, hi = max(0, d), min(N, N + d); Sr[:, lo - d:hi - d, i] = S[:, lo:hi, i]
    dr = ds[Sr.argmin(2)]; xr = np.clip(np.rint(J - D).astype(int), 0, N - 1)
    ok = (np.abs(dr[I, xr] - D) <= 1.5) & (J - D >= 0)
    F = np.where(ok, D, np.nan)                         # hidden pixels belong to the farther neighbour in the row
    for y in range(H):
        g = np.flatnonzero(ok[y])
        if len(g) < 5: F[y] = np.median(D); continue
        i = np.searchsorted(g, np.arange(N)); l = F[y, g[np.clip(i - 1, 0, len(g) - 1)]]; rr = F[y, g[np.clip(i, 0, len(g) - 1)]]
        F[y] = np.where(ok[y], F[y], np.minimum(l, rr))
    F = ndi.median_filter(F, 5, mode="nearest")
    for _ in range(3):                                  # smooth inside surfaces, never across a step
        P = np.pad(F, 6, mode="edge"); num = np.zeros_like(F); den = np.zeros_like(F)
        for j in range(-6, 7, 2):
            for i in range(-6, 7, 2):
                q = P[6 + j:6 + j + H, 6 + i:6 + i + N]; w = np.exp(-(i * i + j * j) / 40. - (q - F) ** 2 / (2 * .6 ** 2)); num += w * q; den += w
        F = num / den
    if len(_cache) > 60: _cache.clear()
    _cache[key] = F
    return F


# ---------------------------------------------------------------- the left image carried through a map
def _carry(LW, D):
    """right image of the surface D(x, y) that carries the left image; nan where the right camera sees something the left one does not"""
    co = ndi.spline_filter(LW, 3, mode="mirror"); X = np.full((H, N), np.nan); Z = np.full((H, N), -np.inf); x = np.arange(N - 1); rows = np.arange(H)
    t0 = x - D[:, :-1]; t1 = x + 1 - D[:, 1:]; good = (t1 > t0) & (np.abs(D[:, 1:] - D[:, :-1]) < .8); c0 = np.ceil(t0 - 1e-9)
    for s in range(3):
        c = c0 + s; hit = good & (c <= t1 + 1e-9) & (c >= 0) & (c < N); y, i = np.nonzero(hit); u = np.clip((c[y, i] - t0[y, i]) / (t1 - t0)[y, i], 0, 1)
        z = D[y, i] + u * (D[y, i + 1] - D[y, i]); o = np.argsort(z, kind="stable"); y, i, u, z = y[o], i[o], u[o], z[o]; ci = c[y, i].astype(int)
        win = z >= Z[y, ci]; y, i, u, z, ci = y[win], i[win], u[win], z[win], ci[win]; Z[y, ci] = z; X[y, ci] = i + u
    see = np.isfinite(X); out = np.full((H, N), np.nan)
    out[see] = ndi.map_coordinates(co, [np.broadcast_to(rows[:, None], X.shape)[see], X[see]], order=3, mode="mirror", prefilter=False)
    return out, see


def _material(r, guess, rng):
    LW, RW = r["LW"], r["RW"]; D = _map(LW, RW)
    base, see = _carry(LW, D); res = np.where(see, RW - np.nan_to_num(base), 0.)
    med = np.median(res[see]); sd = 1.4826 * np.median(np.abs(res[see] - med)) + .3
    good = see & (np.abs(res - med) < 8 * sd + 6)
    w = ndi.gaussian_filter(good.astype(float), 8) + 1e-6; low = ndi.gaussian_filter(np.where(good, res, 0.), 8) / w       # brightness difference, stays in place
    hf = np.where(good, res - low, 0.)
    g2 = lambda I: ndi.uniform_filter(np.gradient(I, axis=1) ** 2, 3)
    G = g2(np.where(see, np.nan_to_num(base), RW)); q = np.quantile(G[good], np.linspace(0, 1, 9)); xs, ys = [], []
    for lo, hi in zip(q[:-1], q[1:]):
        m = good & (G >= lo) & (G <= hi)
        if m.sum() > 50: xs.append(G[m].mean()); ys.append((1.4826 * np.median(np.abs(hf[m]))) ** 2 + .05)
    xs, ys = np.array(xs), np.array(ys); A = np.c_[np.ones(len(xs)), xs] / ys[:, None]
    from scipy.optimize import nnls
    p = nnls(A, np.ones(len(xs)))[0]; sig = lambda g: np.sqrt(np.maximum(p[0] + p[1] * g, .05))
    unit = np.clip(np.where(good, hf / sig(G), 0.), -4, 4)
    # displaced real camera difference: other rows, other columns, holes filled from a second displacement
    def move(U): return np.roll(U[::-1] if rng.random() < .5 else U, (int(rng.integers(8, 57)), int(rng.integers(20, 190))), (0, 1))
    st = rng.bit_generator.state; u1 = move(unit); rng.bit_generator.state = st; g1 = move(good.astype(float)) > 0; u = np.where(g1, u1, move(unit))
    # the new answer
    d0 = float(D[32, C]); lo, hi = max(-3., .5 - d0), min(3., 59.5 - d0)
    if hi - lo < 1: lo, hi = (0., 3.) if d0 < 30 else (-3., 0.)
    delta = float(rng.uniform(lo, hi))
    if abs(d0 + delta - float(guess)) < .15: delta += .4 if delta < (lo + hi) / 2 else -.4
    new, see2 = _carry(LW, D + delta); k = int(np.rint(delta)); real = _moved(RW, k)
    out = np.where(see2, np.nan_to_num(new) + _moved(low, k) + u * sig(g2(np.where(see2, np.nan_to_num(new), real))), real)
    return _pair(r, LW.copy(), np.clip(np.rint(out), 0, 255)), np.array([d0 + delta])


# ---------------------------------------------------------------- what the test calls
def prepare(r, rng):
    return r                                            # moving the crop by whole columns leaves no trace


def balance(r, guess, rng):
    k = _pick(float(guess[0]), 2, 5, rng); return _shift(r, k), 1., np.array([float(k)])


def halves(r0, rng):
    """camera noise n of the recording's own strength, displaced from the recording's own fine grain, added once as +n and once as -n to both images: the right answer
    stays, and half the difference of the two answers is the response to one portion of camera noise, which is the random error of the answer to r0"""
    out = [dict(), dict()]
    for key in ("LW", "RW"):
        I = r0[key]; v = (I[1:, 1:] - I[1:, :-1] - I[:-1, 1:] + I[:-1, :-1]) / 2; s = _noise(I); loc = np.sqrt(np.maximum(ndi.uniform_filter(v * v, 7), 0)) + .1
        n = np.pad(np.clip(v / loc, -3.5, 3.5), ((0, 1), (0, 1)), mode="reflect")
        n = n.ravel()[rng.permutation(n.size)].reshape(I.shape) * s
        for o, t in zip(out, (1, -1)): o[key] = np.clip(np.rint(I + t * n), 0, 255)
    return tuple(_pair(r0, o["LW"], o["RW"]) for o in out)


def exchange(r0, rng):
    return None                                         # no balanced state, nothing to exchange


def substitute(r, guess, rng):
    return _material(r, float(guess[0]), rng)


def _stretch(I, s):
    x = C + (np.arange(N) - C) / s
    return np.clip(np.rint(ndi.map_coordinates(I, [np.repeat(np.arange(H)[:, None], N, 1), np.repeat(x[None], H, 0)], order=3, mode="mirror")), 0, 255)


def challenges(r, guess, rng):
    g = float(guess[0]); LW, RW = r["LW"], r["RW"]; z = np.zeros(1); out = []
    k = _pick(g, 8, 20, rng); out.append(("far shift", _shift(r, k), 1., np.array([float(k)])))
    out.append(("upside down", _pair(r, LW[::-1].copy(), RW[::-1].copy()), 1., z))
    out.append(("negative", _pair(r, 255. - LW, 255. - RW), 1., z))
    a = float(rng.choice([.9, .94, 1.06, 1.1])); m = RW.mean(); o = float(rng.uniform(-6, 6))
    out.append(("brightness", _pair(r, LW.copy(), np.clip(np.rint(a * (RW - m) + m + o), 0, 255)), 1., z))
    # columns 1.2 times wider (or narrower) in both images about the sensor column of the point: disparity times s
    s = 1.2 if g < 48 else .85
    out.append(("stretch", _pair(r, _stretch(LW, s), _stretch(RW, s)), s, z))
    # the outer 14 rows on both sides belong to another object, 4 to 8 columns nearer or farther; row 32 is not touched
    k = _pick(g, 4, 8, rng); R2 = RW.copy(); M = _moved(RW, k); R2[:14] = M[:14]; R2[-14:] = M[-14:]
    out.append(("other object", _pair(r, LW.copy(), R2), 1., z))
    return out
