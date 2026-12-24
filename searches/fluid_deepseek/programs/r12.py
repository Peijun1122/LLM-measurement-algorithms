import numpy as np
from scipy import ndimage as nd

N = 128
C = 63.5
C0 = 64
R = 18
YY, XX = np.mgrid[:N, :N].astype(float)
RX = XX - C
RY = YY - C
Q = np.maximum(np.abs(RX), np.abs(RY))
TAPER = np.clip((12.0 - Q) / 1.0, 0.0, 1.0)
CE = TAPER > 0.35


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if (not np.isfinite(d)) or d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    da = A - G
    db = B - G
    ha = da - nd.gaussian_filter(da, 3.0)
    hb = db - nd.gaussian_filter(db, 3.0)
    cen = ha[CE]
    med = float(np.median(cen))
    mad = 1.4826 * float(np.median(np.abs(cen - med))) + 1e-9
    t = ha - med
    pos = t[CE]
    pos = pos[pos > 0.0]
    p99 = float(np.percentile(pos, 99.0)) if pos.size else 1.0
    sc = max(0.45 * p99, 4.0 * mad, 1e-6)
    za = np.arcsinh((ha - med) / sc)
    zb = np.arcsinh((hb - med) / sc)
    return za, zb


def _count_particles(za):
    S = nd.gaussian_filter(za, 0.65)
    cen = S[CE]
    med = float(np.median(cen))
    mad = 1.4826 * float(np.median(np.abs(cen - med))) + 1e-6
    thr = max(med + 2.4 * mad, 0.22)
    mx = nd.maximum_filter(S, size=3)
    pk = (S == mx) & (S > thr) & CE
    return int(pk.sum())


def _weight(sig, ox=0.0, oy=0.0):
    r2 = (RX - ox) ** 2 + (RY - oy) ** 2
    return np.exp(-r2 / (2.0 * sig * sig)) * TAPER


def _extract(S, maxn, ratio, absmin):
    W = S.copy()
    out = []
    ny, nx = S.shape
    for k in range(maxn):
        idx = int(np.argmax(W))
        i, j = divmod(idx, nx)
        q = float(S[i, j])
        if (not np.isfinite(q)) or q <= 0.0 or q < absmin:
            break
        if k > 0 and q < max(absmin, ratio * out[0][2]):
            break
        u = float(j - R)
        v = float(i - R)
        if 0 < i < ny - 1 and 0 < j < nx - 1:
            l = float(S[i, j - 1])
            r = float(S[i, j + 1])
            a = float(S[i - 1, j])
            b = float(S[i + 1, j])
            if min(l, r, a, b) > -0.75:
                u += _p3(l, q, r)
                v += _p3(a, q, b)
        out.append((u, v, q))
        i0 = max(0, i - 2)
        i1 = min(ny, i + 3)
        j0 = max(0, j - 2)
        j1 = min(nx, j + 3)
        W[i0:i1, j0:j1] = -1.0
    return out


def _patch(w, za, FB, FB2, maxn=2, ratio=0.68, absmin=0.12):
    M0 = float(w.sum())
    if M0 <= 1e-9:
        return []
    wa = w * za
    A1 = float(wa.sum())
    A2 = float((wa * za).sum())
    varA = A2 - A1 * A1 / M0
    if (not np.isfinite(varA)) or varA <= 1e-10:
        return []

    FW = np.fft.rfft2(w)
    FA = np.fft.rfft2(wa)
    cAB = np.fft.fftshift(np.fft.irfft2(np.conj(FA) * FB, s=(N, N)))
    cB = np.fft.fftshift(np.fft.irfft2(np.conj(FW) * FB, s=(N, N)))
    cB2 = np.fft.fftshift(np.fft.irfft2(np.conj(FW) * FB2, s=(N, N)))

    sl = slice(C0 - R, C0 + R + 1)
    cb = cB[sl, sl]
    cb2 = cB2[sl, sl]
    cab = cAB[sl, sl]
    num = cab - A1 * cb / M0
    vb = cb2 - cb * cb / M0
    ok = vb > max(1e-10, 0.02 * varA)
    ncc = np.full(num.shape, -1.0, dtype=float)
    if np.any(ok):
        ncc[ok] = num[ok] / np.sqrt(varA * vb[ok])
        ncc = np.clip(ncc, -1.5, 1.5)
    return _extract(ncc, maxn, ratio, absmin)


def _combine(peaks):
    if not peaks:
        return None
    qs = np.array([max(float(p[2]), 1e-6) for p in peaks])
    us = np.array([float(p[0]) for p in peaks])
    vs = np.array([float(p[1]) for p in peaks])
    sw = float(qs.sum())
    return float((qs * us).sum() / sw), float((qs * vs).sum() / sw), float(np.max(qs))


def estimate(A, B, G):
    za, zb = _prep(A, B, G)
    if float(np.max(np.abs(za[CE]))) <= 1e-12:
        return 0.0, 0.0

    FB = np.fft.rfft2(zb)
    FB2 = np.fft.rfft2(zb * zb)

    npart = _count_particles(za)
    gol = _patch(TAPER, za, FB, FB2, maxn=3, ratio=0.55, absmin=0.07)
    gc = _combine(gol)

    if npart < 8:
        if gc is None:
            return 0.0, 0.0
        return float(np.clip(gc[0], -30.0, 30.0)), float(np.clip(gc[1], -30.0, 30.0))

    dense = npart >= 28
    sig = 3.2 if dense else 4.3
    nodes = (-2.6, 0.0, 2.6)
    gw = (5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0)

    us = []
    vs = []
    qs = []
    ws = []
    for iy, oy in enumerate(nodes):
        for ix, ox in enumerate(nodes):
            w = _weight(sig, ox, oy)
            pk = _patch(w, za, FB, FB2, maxn=2, ratio=0.68, absmin=0.10)
            if not pk:
                continue
            pc = _combine(pk)
            if pc is None:
                continue
            u, v, q = pc
            spatial = gw[ix] * gw[iy]
            qual = max(0.03, min(1.2, q))
            wt = spatial * qual * qual
            us.append(u)
            vs.append(v)
            qs.append(q)
            ws.append(wt)

    if len(us) < 2:
        if gc is None:
            return 0.0, 0.0
        return float(gc[0]), float(gc[1])

    us = np.array(us, float)
    vs = np.array(vs, float)
    qs = np.array(qs, float)
    ws = np.array(ws, float)

    mu = float((ws * us).sum() / (ws.sum() + 1e-12))
    mv = float((ws * vs).sum() / (ws.sum() + 1e-12))
    dist = np.hypot(us - mu, vs - mv)
    keep = ~(((dist > 8.0) & (qs < 0.90)) | ((dist > 5.5) & (qs < 0.55)))
    if np.count_nonzero(keep) >= 2:
        us, vs, qs, ws = us[keep], vs[keep], qs[keep], ws[keep]

    sw = float(ws.sum()) + 1e-12
    u = float((ws * us).sum() / sw)
    v = float((ws * vs).sum() / sw)

    if gc is not None:
        dg = np.hypot(u - gc[0], v - gc[1])
        if dg < 0.55:
            u = 0.85 * u + 0.15 * gc[0]
            v = 0.85 * v + 0.15 * gc[1]

    if not np.isfinite(u):
        u = 0.0
    if not np.isfinite(v):
        v = 0.0
    return float(np.clip(u, -30.0, 30.0)), float(np.clip(v, -30.0, 30.0))
