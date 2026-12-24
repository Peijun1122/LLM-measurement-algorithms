import numpy as np
from scipy import ndimage as nd

_N = 32
_R = 9
_MID = _N // 2
_SCALE = 20.0
_V10 = 8.25
_VWIN = 18.0


def _feature(F, G):
    d = np.asarray(F, dtype=float) - np.asarray(G, dtype=float)
    s = (nd.gaussian_filter(d, 0.7, mode='nearest') -
         nd.gaussian_filter(d, 2.4, mode='nearest'))
    med = float(np.median(s))
    mad = 1.4826 * float(np.median(np.abs(s - med))) + 1e-9
    z = (s - med) / mad
    return np.clip(z - 1.2, 0.0, 10.0)


def _parabola(l, m, r):
    den = l - 2.0 * m + r
    if not np.isfinite(den) or den >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / den, -0.5, 0.5))


def _peak_shift(cs, row, col):
    # row, col are absolute indices in the shifted N x N correlation array
    if row <= 0 or col <= 0 or row >= _N - 1 or col >= _N - 1:
        return None
    dx = _parabola(cs[row, col - 1], cs[row, col], cs[row, col + 1])
    dy = _parabola(cs[row - 1, col], cs[row, col], cs[row + 1, col])
    u = float(col - _MID) + dx
    v = float(row - _MID) + dy
    if abs(u) > 9.2 or abs(v) > 9.2:
        return None
    return u, v


def _fallback(fa, fb):
    n = 80
    k = (fa.shape[0] - n) // 2
    aa = fa[k:k + n, k:k + n].copy()
    bb = fb[k:k + n, k:k + n].copy()
    w = np.outer(np.hanning(n), np.hanning(n))
    sw = float(w.sum()) + 1e-12
    aa = (aa - float((aa * w).sum()) / sw) * w
    bb = (bb - float((bb * w).sum()) / sw) * w
    ea = float((aa * aa).sum())
    eb = float((bb * bb).sum())
    if ea <= 1e-12 or eb <= 1e-12:
        return 0.0, 0.0
    c = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    ) / (np.sqrt(ea * eb) + 1e-15)
    mid = n // 2
    R = 9
    sub = c[mid - R:mid + R + 1, mid - R:mid + R + 1]
    j, i = np.unravel_index(np.argmax(sub), sub.shape)
    if j == 0 or i == 0 or j == 2 * R or i == 2 * R:
        return float(i - R), float(j - R)
    row, col = mid - R + int(j), mid - R + int(i)
    dx = _parabola(c[row, col - 1], c[row, col], c[row, col + 1])
    dy = _parabola(c[row - 1, col], c[row, col], c[row + 1, col])
    u = float(i - R) + dx
    v = float(j - R) + dy
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))


def estimate(A, B, G):
    fa = _feature(A, G)
    fb = _feature(B, G)

    offs = np.arange(-30, 31, 6)
    centers = [(int(ox), int(oy)) for oy in offs for ox in offs]
    m = len(centers)
    pa = np.empty((m, _N, _N), dtype=float)
    pb = np.empty((m, _N, _N), dtype=float)

    for q, (ox, oy) in enumerate(centers):
        x0 = 48 + ox
        y0 = 48 + oy
        pa[q] = fa[y0:y0 + _N, x0:x0 + _N]
        pb[q] = fb[y0:y0 + _N, x0:x0 + _N]

    w = np.outer(np.hanning(_N), np.hanning(_N))
    sw = float(w.sum()) + 1e-12
    ma = (pa * w[None, :, :]).sum(axis=(1, 2), keepdims=True) / sw
    mb = (pb * w[None, :, :]).sum(axis=(1, 2), keepdims=True) / sw
    pa = (pa - ma) * w[None, :, :]
    pb = (pb - mb) * w[None, :, :]

    ea = (pa * pa).sum(axis=(1, 2))
    eb = (pb * pb).sum(axis=(1, 2))
    valid = (ea > 1e-8) & (eb > 1e-8)

    Fa = np.fft.fft2(pa, axes=(1, 2))
    Fb = np.fft.fft2(pb, axes=(1, 2))
    C = np.fft.ifft2(np.conj(Fa) * Fb, axes=(1, 2)).real
    den = np.sqrt(np.maximum(ea * eb, 1e-30))
    C = C / den[:, None, None]

    Cs = np.fft.fftshift(C, axes=(1, 2))
    sl = slice(_MID - _R, _MID + _R + 1)
    S = Cs[:, sl, sl].copy()
    S[~valid, :, :] = -1e9

    meds = np.median(S, axis=(1, 2))
    mads = 1.4826 * np.median(np.abs(S - meds[:, None, None]), axis=(1, 2))

    xs = []
    ys = []
    us = []
    vs = []
    ws = []

    for q, (ox, oy) in enumerate(centers):
        if not valid[q]:
            continue
        sub = S[q]
        flat = int(np.argmax(sub))
        r, c = divmod(flat, 2 * _R + 1)
        if r == 0 or c == 0 or r == 2 * _R or c == 2 * _R:
            continue
        pk = float(sub[r, c])
        mad = max(float(mads[q]), 0.015)
        z = (pk - float(meds[q])) / mad
        if z <= 2.4 or pk <= 0.0:
            continue

        sp = 1.0 - (ox * ox + oy * oy) / (2.0 * 17.0 * 17.0)
        swgt = float(np.exp(sp))
        qz = max(min(z, 8.0) - 2.2, 0.0)
        base = (qz * qz) * max(pk, 0.05) * swgt

        # First peak.
        ar, ac = _MID - _R + r, _MID - _R + c
        sh = _peak_shift(Cs[q], ar, ac)
        if sh is not None:
            xs.append(float(ox)); ys.append(float(oy))
            us.append(sh[0]); vs.append(sh[1]); ws.append(base)

        # A second comparable peak can represent the other side of a shear layer.
        yy, xx = np.mgrid[:2 * _R + 1, :2 * _R + 1]
        mask = ((yy - r) ** 2 + (xx - c) ** 2) < 9.0
        tmp = sub.copy()
        tmp[mask] = -1e9
        flat2 = int(np.argmax(tmp))
        r2, c2 = divmod(flat2, 2 * _R + 1)
        if (r2 > 0 and c2 > 0 and r2 < 2 * _R and c2 < 2 * _R):
            pk2 = float(sub[r2, c2])
            z2 = (pk2 - float(meds[q])) / mad
            if pk2 > 0.60 * pk and z2 > 3.2:
                ar2, ac2 = _MID - _R + r2, _MID - _R + c2
                sh2 = _peak_shift(Cs[q], ar2, ac2)
                if sh2 is not None:
                    ratio = pk2 / (pk + 1e-12)
                    xs.append(float(ox)); ys.append(float(oy))
                    us.append(sh2[0]); vs.append(sh2[1])
                    ws.append(base * ratio * ratio)

    if len(us) < 8:
        return _fallback(fa, fb)

    x = np.asarray(xs, dtype=float) / _SCALE
    y = np.asarray(ys, dtype=float) / _SCALE
    Bm = np.column_stack((
        np.ones(len(x)), x, y, x * x, x * y, y * y
    ))
    D = np.column_stack((np.asarray(us, dtype=float),
                         np.asarray(vs, dtype=float)))
    base_w = np.asarray(ws, dtype=float)
    base_w = np.clip(base_w, 1e-6, 1e4)

    reg_diag = np.array([0.0, 0.2, 0.2, 1.5, 1.5, 1.5], dtype=float)
    W = base_w.copy()
    coefs = np.zeros((6, 2), dtype=float)

    for _ in range(5):
        H = Bm.T @ (Bm * W[:, None])
        rhs = Bm.T @ (W[:, None] * D)
        tr = float(np.trace(H)) + 1e-12
        H = H + np.diag(1e-5 * tr * reg_diag) + np.eye(6) * 1e-10
        try:
            coefs = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            coefs = np.linalg.lstsq(H, rhs, rcond=None)[0]

        pred = Bm @ coefs
        res = np.sqrt((D[:, 0] - pred[:, 0]) ** 2 +
                      (D[:, 1] - pred[:, 1]) ** 2)
        sc = max(0.30, 1.4826 * float(np.median(res)))
        rob = 1.0 / (1.0 + (res / (2.5 * sc)) ** 2)
        W = base_w * rob

    # Remove the averaging over the product of two Hann windows, then add the
    # requested mean over the central 10x10 block.
    curv = (_V10 - _VWIN) / (_SCALE * _SCALE)
    u = float(coefs[0, 0] + curv * (coefs[3, 0] + coefs[5, 0]))
    v = float(coefs[0, 1] + curv * (coefs[3, 1] + coefs[5, 1]))
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))
