import numpy as np
from scipy import ndimage as nd


def _prep(I, G):
    d = np.asarray(I, float) - np.asarray(G, float)
    p = nd.gaussian_filter(d, 0.6, mode='nearest')
    bg = nd.gaussian_filter(p, 4.0, mode='nearest')
    h = p - bg
    med = float(np.median(h))
    sig = 1.4826 * float(np.median(np.abs(h - med))) + 1e-9
    s = np.maximum(h - med - 0.5 * sig, 0.0)
    return s, sig


def _batch_corr(sA, sB, ca, cb, W, R, N):
    m = len(ca)
    Wb = W + 2 * R
    FA = np.zeros((m, N, N), dtype=np.float64)
    FB = np.zeros((m, N, N), dtype=np.float64)
    w = np.outer(np.hanning(W), np.hanning(W))
    ws = float(w.sum()) + 1e-12

    for k in range(m):
        cx, cy = ca[k]
        bx, by = cb[k]

        x0 = int(round(cx - (W - 1) / 2.0))
        y0 = int(round(cy - (W - 1) / 2.0))
        x1 = int(round(bx - (Wb - 1) / 2.0))
        y1 = int(round(by - (Wb - 1) / 2.0))

        Ap = sA[y0:y0 + W, x0:x0 + W]
        if Ap.shape != (W, W):
            continue
        wm = float((Ap * w).sum()) / ws
        a = (Ap - wm) * w
        na = float(np.sqrt((a * a).sum()))
        if na > 1e-12:
            a = a / na
        else:
            a = np.zeros_like(a)

        Bp = sB[y1:y1 + Wb, x1:x1 + Wb]
        if Bp.shape != (Wb, Wb):
            continue
        b = Bp - float(Bp.mean())
        nb = float(np.sqrt((b * b).sum()))
        if nb > 1e-12:
            b = b / nb
        else:
            b = np.zeros_like(b)

        FA[k, 0:W, 0:W] = a[::-1, ::-1]
        FB[k, 0:Wb, 0:Wb] = b

    F1 = np.fft.rfft2(FA, axes=(-2, -1))
    F2 = np.fft.rfft2(FB, axes=(-2, -1))
    Cf = np.fft.irfft2(F1 * F2, s=(N, N), axes=(-2, -1))
    return Cf[:, W - 1:Wb, W - 1:Wb]


def _subpix(C, j, i, bg):
    n = C.shape[0]
    c0 = C[j, i] - bg
    dx = dy = 0.0

    if 0 < i < n - 1 and 0 < j < n - 1:
        cl = C[j, i - 1] - bg
        cr = C[j, i + 1] - bg
        cu = C[j - 1, i] - bg
        cd = C[j + 1, i] - bg

        if min(c0, cl, cr) > 1e-9:
            ll, lr = np.log(cl), np.log(cr)
            den = 2.0 * np.log(c0) - ll - lr
            if den > 1e-9:
                dx = 0.5 * (lr - ll) / den
            else:
                den2 = cl - 2.0 * c0 + cr
                if den2 < -1e-9:
                    dx = 0.5 * (cl - cr) / den2
        else:
            den2 = cl - 2.0 * c0 + cr
            if den2 < -1e-9:
                dx = 0.5 * (cl - cr) / den2

        if min(c0, cu, cd) > 1e-9:
            lu, ld = np.log(cu), np.log(cd)
            den = 2.0 * np.log(c0) - lu - ld
            if den > 1e-9:
                dy = 0.5 * (ld - lu) / den
            else:
                den2 = cu - 2.0 * c0 + cd
                if den2 < -1e-9:
                    dy = 0.5 * (cu - cd) / den2
        else:
            den2 = cu - 2.0 * c0 + cd
            if den2 < -1e-9:
                dy = 0.5 * (cu - cd) / den2

    dx = float(np.clip(dx, -0.5, 0.5))
    dy = float(np.clip(dy, -0.5, 0.5))
    return dx, dy


def _extract(C, R):
    n = 2 * R + 1
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    lim = 8.2 if R >= 8 else 7.2
    mask = (xx * xx + yy * yy) <= lim * lim

    vals = C[mask]
    bg = float(np.median(vals))
    mad = 1.4826 * float(np.median(np.abs(vals - bg))) + 1e-12
    cmax = float(np.max(vals))
    hmax = cmax - bg
    z = hmax / mad

    if hmax <= 1e-12:
        return 0.0, 0.0, 0.0, 1

    mx = nd.maximum_filter(C, size=3, mode='nearest')
    loc = (C == mx) & mask
    thr = bg + max(3.0 * mad, 0.18 * hmax)
    cand = np.argwhere(loc & (C > thr))

    if len(cand) == 0:
        ij = np.argwhere(mask)
        k = int(np.argmax(C[mask]))
        j, i = int(ij[k, 0]), int(ij[k, 1])
        dx, dy = _subpix(C, j, i, bg)
        return float(i - R + dx), float(j - R + dy), z, 1

    js = cand[:, 0]
    is_ = cand[:, 1]
    hs = C[js, is_] - bg
    order = np.argsort(hs)[::-1][:4]

    sw = 0.0
    sx = 0.0
    sy = 0.0
    used = 0
    hcut = max(3.0 * mad, 0.18 * hmax)

    for o in order:
        j = int(js[o])
        i = int(is_[o])
        hh = float(C[j, i] - bg)
        if hh < hcut and used > 0:
            continue
        dx, dy = _subpix(C, j, i, bg)
        wt = max(hh, 1e-12)
        sx += wt * (i - R + dx)
        sy += wt * (j - R + dy)
        sw += wt
        used += 1

    if sw <= 1e-12:
        return 0.0, 0.0, 0.0, 1
    return float(sx / sw), float(sy / sw), z, used


def estimate(A, B, G):
    sA, sigA = _prep(A, G)
    sB, _ = _prep(B, G)

    mx = nd.maximum_filter(sA, size=3, mode='nearest')
    pk = np.argwhere((sA == mx) & (sA > 1.5 * sigA))
    py = pk[:, 0].astype(float) if len(pk) else np.zeros(0)
    px = pk[:, 1].astype(float) if len(pk) else np.zeros(0)

    grid = [60.5, 63.5, 66.5]
    centers = [(x, y) for y in grid for x in grid]

    # Coarse pass: wide, stabilised local displacement, allowing multiple peaks.
    Cc = _batch_corr(sA, sB, centers, centers, W=36, R=8, N=128)
    coarse = []
    for k in range(len(centers)):
        ux, vy, zc, nc = _extract(Cc[k], 8)
        coarse.append((ux, vy, zc))

    # Fine pass: recenter B around the coarse estimate and use a smaller window.
    cb = []
    shifts = []
    for k, (cx, cy) in enumerate(centers):
        ux, vy, zc = coarse[k]
        sx = int(round(ux))
        sy = int(round(vy))
        sx = int(np.clip(sx, -8, 8))
        sy = int(np.clip(sy, -8, 8))
        shifts.append((sx, sy))
        cb.append((cx + sx, cy + sy))

    Cf = _batch_corr(sA, sB, centers, cb, W=26, R=6, N=64)

    ans_u = 0.0
    ans_v = 0.0

    for k, (cx, cy) in enumerate(centers):
        uc, vc, zc = coarse[k]
        rf_u, rf_v, zf, nf = _extract(Cf[k], 6)
        sx, sy = shifts[k]
        uf = float(sx + rf_u)
        vf = float(sy + rf_v)

        if len(px):
            cnt = int(np.count_nonzero(
                (np.abs(px - cx) <= 13.0) & (np.abs(py - cy) <= 13.0)
            ))
        else:
            cnt = 0

        if cnt <= 1:
            alpha = 0.15
        else:
            alpha = min(1.0, cnt / 12.0)

        if zf < 2.0:
            alpha *= 0.25
        elif zf < 3.5:
            alpha *= 0.70

        if zc < 2.0 and zf > 3.0:
            alpha = max(alpha, 0.80)

        alpha = float(np.clip(alpha, 0.0, 1.0))
        ans_u += (1.0 - alpha) * uc + alpha * uf
        ans_v += (1.0 - alpha) * vc + alpha * vf

    scale = 1.0 / len(centers)
    return float(ans_u * scale), float(ans_v * scale)
