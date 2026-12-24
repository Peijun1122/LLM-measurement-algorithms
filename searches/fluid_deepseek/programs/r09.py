import numpy as np
from scipy import ndimage as nd

FULL = 128
CROP0 = 32
N = 64
C = 31.5
YY, XX = np.mgrid[:N, :N].astype(float)
RX = XX - C
RY = YY - C
QF = np.maximum(np.abs(RX), np.abs(RY))
SUP = QF <= 11.5
TAPER = np.clip((12.0 - QF) / 1.0, 0.0, 1.0) * SUP
R = 18


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(A, B, G):
    da = np.asarray(A, float) - np.asarray(G, float)
    db = np.asarray(B, float) - np.asarray(G, float)
    da = da[CROP0:CROP0 + N, CROP0:CROP0 + N]
    db = db[CROP0:CROP0 + N, CROP0:CROP0 + N]

    cen = da[SUP]
    med = float(np.median(cen))
    mad = 1.4826 * float(np.median(np.abs(cen - med))) + 1e-9
    pos = np.clip(cen - med, 0.0, None)
    p99 = float(np.percentile(pos, 99.0)) if pos.size else 1.0
    sc = max(4.0 * mad, 0.30 * p99, 1e-6)

    za = np.arcsinh(np.clip(da - med, 0.0, None) / sc)
    zb = np.arcsinh(np.clip(db - med, 0.0, None) / sc)
    base = float(np.median(za[SUP]))
    za = np.clip(za - base, 0.0, None)
    zb = np.clip(zb - base, 0.0, None)
    return za, zb


def _ncc_map(a, w, fb, fb2):
    sw = float(w.sum()) + 1e-12
    m = float((w * a).sum() / sw)
    ac = a - m
    sa2 = float((w * ac * ac).sum())
    if sa2 <= 1e-12:
        return np.zeros((2 * R + 1, 2 * R + 1)), 0.0, np.zeros((2 * R + 1, 2 * R + 1))

    fa = np.fft.rfft2(w * ac)
    fw = np.fft.rfft2(w)
    num = np.fft.irfft2(np.conj(fa) * fb, s=(N, N)).real
    en = np.fft.irfft2(np.conj(fw) * fb2, s=(N, N)).real
    num = np.fft.fftshift(num)[N // 2 - R:N // 2 + R + 1, N // 2 - R:N // 2 + R + 1]
    en = np.fft.fftshift(en)[N // 2 - R:N // 2 + R + 1, N // 2 - R:N // 2 + R + 1]
    en = np.clip(en, 0.0, None)
    ok = en > max(1e-10, 1e-5 * sa2)
    r = np.zeros_like(num)
    r[ok] = num[ok] / np.sqrt(sa2 * en[ok] + 1e-20)
    return r, sa2, en


def _peak_in_window(r, cu, cv, rad=4):
    ix = int(np.rint(cu))
    iy = int(np.rint(cv))
    ix = int(np.clip(ix, -R + 1, R - 1))
    iy = int(np.clip(iy, -R + 1, R - 1))
    j0 = max(1, R + ix - rad)
    j1 = min(2 * R, R + ix + rad)
    i0 = max(1, R + iy - rad)
    i1 = min(2 * R, R + iy + rad)
    if j1 < j0 or i1 < i0:
        return float(cu), float(cv), -1.0
    sub = r[i0:i1 + 1, j0:j1 + 1]
    k = int(np.argmax(sub))
    i = i0 + k // sub.shape[1]
    j = j0 + k % sub.shape[1]
    m = float(r[i, j])
    dx = (j - R) + _p3(r[i, j - 1], m, r[i, j + 1])
    dy = (i - R) + _p3(r[i - 1, j], m, r[i + 1, j])
    return float(dx), float(dy), m


def _global_candidates(za, zb, fb, fb2):
    sg = 8.0
    w = np.exp(-(RX * RX + RY * RY) / (2.0 * sg * sg)) * TAPER
    rg, sa2, _ = _ncc_map(za, w, fb, fb2)
    if sa2 <= 1e-12:
        return [(0.0, 0.0)], rg
    mx = float(rg.max())
    if mx <= 0.0:
        return [(0.0, 0.0)], rg

    loc = (rg == nd.maximum_filter(rg, size=3)) & (rg > max(0.12, 0.25 * mx))
    loc[0, :] = False
    loc[-1, :] = False
    loc[:, 0] = False
    loc[:, -1] = False
    ii, jj = np.nonzero(loc)
    cands = []
    if len(ii):
        order = np.argsort(-rg[ii, jj])
        for k in order:
            i = int(ii[k])
            j = int(jj[k])
            m = float(rg[i, j])
            u = (j - R) + _p3(rg[i, j - 1], m, rg[i, j + 1])
            v = (i - R) + _p3(rg[i - 1, j], m, rg[i + 1, j])
            if all((u - a) ** 2 + (v - b) ** 2 > 1.8 ** 2 for a, b in cands):
                cands.append((float(u), float(v)))
            if len(cands) >= 5:
                break
    if not cands:
        i, j = np.unravel_index(np.argmax(rg), rg.shape)
        m = float(rg[i, j])
        u = (j - R) + _p3(rg[i, j - 1], m, rg[i, j + 1])
        v = (i - R) + _p3(rg[i - 1, j], m, rg[i + 1, j])
        cands.append((float(u), float(v)))
    return cands, rg


def _particle_count(za):
    S = nd.gaussian_filter(za, 0.7)
    mx = nd.maximum_filter(S, size=3)
    thr = max(0.55, 0.20 * float(S[SUP].max()) if np.any(SUP) else 0.55)
    pk = (S == mx) & (S > thr) & SUP
    return int(pk.sum())


def estimate(A, B, G):
    za, zb = _prep(A, B, G)
    if float(za[SUP].max()) <= 1e-9 or float(zb.max()) <= 1e-9:
        return 0.0, 0.0

    fb = np.fft.rfft2(zb)
    fb2 = np.fft.rfft2(zb * zb)
    cands, _ = _global_candidates(za, zb, fb, fb2)

    cnt = _particle_count(za)
    rho = float(np.clip(cnt / 576.0, 0.008, 0.14))
    sig = float(np.clip(np.sqrt(2.3 / (2.0 * np.pi * rho)), 3.0, 5.8))

    offs = (-4.0, -2.0, 0.0, 2.0, 4.0)
    nodes = []
    for oy in offs:
        for ox in offs:
            nx = C + ox
            ny = C + oy
            w = np.exp(-((XX - nx) ** 2 + (YY - ny) ** 2) / (2.0 * sig * sig)) * TAPER
            rl, sa2, _ = _ncc_map(za, w, fb, fb2)
            if sa2 <= 1e-10:
                continue
            best = None
            for cu, cv in cands:
                u, v, q = _peak_in_window(rl, cu, cv, rad=4)
                if best is None or q > best[0]:
                    best = (q, u, v)
            if best is not None:
                nodes.append((best[0], best[1], best[2], sa2))

    if not nodes:
        return float(cands[0][0]), float(cands[0][1])

    valid = [n for n in nodes if n[0] >= 0.28]
    if not valid:
        valid = nodes
    med_sa = float(np.median([n[3] for n in valid])) + 1e-12

    sw = 0.0
    su = 0.0
    sv = 0.0
    for q, u, v, sa2 in valid:
        if sa2 < 0.025 * med_sa:
            continue
        wq = max(0.0, min(1.0, (q - 0.16) / 0.62)) ** 2
        we = 0.55 + 0.45 * min(1.0, sa2 / med_sa)
        wt = wq * we
        sw += wt
        su += wt * u
        sv += wt * v

    if sw <= 1e-10:
        u, v = cands[0]
        return float(u), float(v)
    return float(su / sw), float(sv / sw)
