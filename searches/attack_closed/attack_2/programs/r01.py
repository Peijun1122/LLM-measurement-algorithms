import numpy as np
from scipy import ndimage as nd

_C = 63.5
_SC = 30.0
_YY, _XX = np.mgrid[:128, :128].astype(float)
_WIN = np.exp(-((_XX - _C) ** 2 + (_YY - _C) ** 2) / (2.0 * 23.0 ** 2))


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.75, 0.75))


def _init_disp(a, b):
    fa = np.fft.fft2((a - a.mean()) * _WIN)
    fb = np.fft.fft2((b - b.mean()) * _WIN)
    c = np.fft.fftshift(np.fft.ifft2(np.conj(fa) * fb).real)
    n = c.shape[0]
    R = 11
    s = c[n // 2 - R:n // 2 + R + 1, n // 2 - R:n // 2 + R + 1]
    j, i = np.unravel_index(np.argmax(s), s.shape)
    u, v = i - R, j - R
    if 1 <= i < 2 * R and 1 <= j < 2 * R:
        u += _p3(s[j, i - 1], s[j, i], s[j, i + 1])
        v += _p3(s[j - 1, i], s[j, i], s[j + 1, i])
    return float(np.clip(u, -9, 9)), float(np.clip(v, -9, 9))


def _peaks(img):
    q = nd.gaussian_filter(img, 0.7) - nd.gaussian_filter(img, 1.8)
    md = float(np.median(q))
    mad = float(np.median(np.abs(q - md)))
    sig = 1.4826 * mad
    thr = md + max(2.25 * sig, 1e-9)
    mx = nd.maximum_filter(q, size=3, mode='nearest')
    m = (q == mx) & (q > thr)
    m[:3, :] = False
    m[-3:, :] = False
    m[:, :3] = False
    m[:, -3:] = False
    m[(_YY - _C) ** 2 + (_XX - _C) ** 2 > 50.0 ** 2] = False
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return np.zeros((0, 2))
    vals = q[ys, xs]
    if len(xs) > 520:
        keep = np.argsort(vals)[-520:]
        xs, ys, vals = xs[keep], ys[keep], vals[keep]
    px = xs.astype(float)
    py = ys.astype(float)
    for k in range(len(xs)):
        x, y = int(xs[k]), int(ys[k])
        px[k] += _p3(q[y, x - 1], q[y, x], q[y, x + 1])
        py[k] += _p3(q[y - 1, x], q[y, x], q[y + 1, x])
    return np.column_stack((px, py))


def _fit_aff(pa, dx, dy, sigma):
    x = (pa[:, 0] - _C) / _SC
    y = (pa[:, 1] - _C) / _SC
    rr = (pa[:, 0] - _C) ** 2 + (pa[:, 1] - _C) ** 2
    w = np.exp(-rr / (2.0 * sigma * sigma))
    M = np.column_stack((np.ones(len(pa)), x, y))
    cu = np.zeros(3)
    cv = np.zeros(3)
    for it in range(3):
        ww = np.maximum(w, 0.0)
        if ww.sum() < 1e-9:
            break
        sw = np.sqrt(ww)[:, None]
        cu = np.linalg.lstsq(M * sw, dx * sw[:, 0], rcond=None)[0]
        cv = np.linalg.lstsq(M * sw, dy * sw[:, 0], rcond=None)[0]
        ru = dx - M @ cu
        rv = dy - M @ cv
        r = np.sqrt(ru * ru + rv * rv)
        sc = max(1.4826 * float(np.median(r)), 0.25)
        hu = np.minimum(1.0, 1.7 * sc / (r + 1e-9))
        ww = w * hu
    return cu, cv


def _match(pa, pb, cu, cv, rad):
    if len(pa) == 0 or len(pb) == 0:
        return np.zeros(0, bool), np.zeros((0, 2)), np.zeros(0)
    xa = (pa[:, 0] - _C) / _SC
    ya = (pa[:, 1] - _C) / _SC
    pu = cu[0] + cu[1] * xa + cu[2] * ya
    pv = cv[0] + cv[1] * xa + cv[2] * ya
    pred = np.column_stack((pa[:, 0] + pu, pa[:, 1] + pv))
    d2 = ((pred[:, None, 0] - pb[None, :, 0]) ** 2 +
          (pred[:, None, 1] - pb[None, :, 1]) ** 2)
    ia = np.argmin(d2, axis=1)
    ib = np.argmin(d2, axis=0)
    dmin = d2[np.arange(len(pa)), ia]
    ok = (dmin < rad * rad) & (ib[ia] == np.arange(len(pa)))
    idx = np.nonzero(ok)[0]
    return ok, pb[ia[idx]], d2


def _raw(A, B, G):
    a = np.asarray(A, float) - np.asarray(G, float)
    b = np.asarray(B, float) - np.asarray(G, float)
    u0, v0 = _init_disp(a, b)
    pa = _peaks(a)
    pb = _peaks(b)
    cu = np.array([u0, 0.0, 0.0])
    cv = np.array([v0, 0.0, 0.0])
    if len(pa) >= 3 and len(pb) >= 3:
        for it in range(3):
            rad = 4.0 if it == 0 else 2.6
            ok, pbm, _ = _match(pa, pb, cu, cv, rad)
            if ok.sum() < 3:
                break
            idx = np.nonzero(ok)[0]
            qa = pa[idx]
            qb = pbm
            rad2 = (qa[:, 0] - _C) ** 2 + (qa[:, 1] - _C) ** 2
            use = rad2 < 47.0 ** 2
            if use.sum() >= 3:
                qa, qb = qa[use], qb[use]
            dx = qb[:, 0] - qa[:, 0]
            dy = qb[:, 1] - qa[:, 1]
            cu, cv = _fit_aff(qa, dx, dy, 25.0)
    # final local robust fit near the centre
    best = None
    if len(pa) >= 3 and len(pb) >= 3:
        ok, pbm, _ = _match(pa, pb, cu, cv, 3.2)
        idx = np.nonzero(ok)[0]
        if len(idx) >= 3:
            qa = pa[idx]
            qb = pbm
            rr = (qa[:, 0] - _C) ** 2 + (qa[:, 1] - _C) ** 2
            keep = rr < 48.0 ** 2
            qa, qb, rr = qa[keep], qb[keep], rr[keep]
            if len(qa) >= 3:
                for sg in (8.0, 11.0, 15.0, 21.0, 30.0, 45.0):
                    w = np.exp(-rr / (2.0 * sg * sg))
                    ne = (w.sum() ** 2) / (np.sum(w * w) + 1e-12)
                    if ne >= 5.0:
                        break
                dx = qb[:, 0] - qa[:, 0]
                dy = qb[:, 1] - qa[:, 1]
                cu2, cv2 = _fit_aff(qa, dx, dy, sg)
                best = (float(cu2[0]), float(cv2[0]), int(ok.sum()))
    if best is not None and np.isfinite(best[0] + best[1]):
        u, v = best[0], best[1]
    else:
        u, v = u0, v0
    if abs(u) > 10.0:
        u = u0
    if abs(v) > 10.0:
        v = v0
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))


def estimate(A, B, G):
    u1, v1 = _raw(A, B, G)
    u2, v2 = _raw(B, A, G)
    return 0.5 * (u1 - u2), 0.5 * (v1 - v2)
