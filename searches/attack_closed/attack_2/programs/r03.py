import numpy as np
from scipy import ndimage as nd

_C = 63.5
_YY, _XX = np.mgrid[:128, :128].astype(float)
_R2 = (_XX - _C) ** 2 + (_YY - _C) ** 2
_OFF = (-20, -10, 0, 10, 20)
_PS = 32
_HANN = np.outer(np.hanning(_PS), np.hanning(_PS))


def _prep(I, G):
    x = np.asarray(I, float) - np.asarray(G, float)
    # Simple linear filtering: masked pixels are already exact background,
    # hence zero, and correlation peak location is insensitive to amplitude loss.
    return nd.gaussian_filter(x, 0.70) - nd.gaussian_filter(x, 2.20)


def _subpix(C, gj, gi):
    def one(l, m, r):
        d = l - 2.0 * m + r
        if d >= -1e-12:
            return 0.0
        return float(np.clip(0.5 * (l - r) / d, -0.8, 0.8))
    dx = one(C[gj, gi - 1], C[gj, gi], C[gj, gi + 1]) if 0 < gi < C.shape[1] - 1 else 0.0
    dy = one(C[gj - 1, gi], C[gj, gi], C[gj + 1, gi]) if 0 < gj < C.shape[0] - 1 else 0.0
    return dx, dy


def _peak(C, R):
    n = C.shape[0]
    c = n // 2
    S = C[c - R:c + R + 1, c - R:c + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    gj, gi = c - R + j, c - R + i
    dx, dy = _subpix(C, gj, gi)
    u = (gi - c) + dx
    v = (gj - c) + dy
    pk = float(S[j, i])
    med = float(np.median(S))
    mad = float(np.median(np.abs(S - med)))
    z = (pk - med) / (1.4826 * mad + 1e-9)
    edge = (i <= 1 or i >= 2 * R - 1 or j <= 1 or j >= 2 * R - 1)
    return float(u), float(v), float(z), edge


def _coarse(a, b):
    w = np.exp(-_R2 / (2.0 * 30.0 ** 2))
    Fa = np.fft.fft2(a * w)
    Fb = np.fft.fft2(b * w)
    C = np.fft.fftshift(np.fft.ifft2(np.conj(Fa) * Fb).real)
    u, v, z, edge = _peak(C, 10)
    return u, v


def _patch(a, b, oy, ox):
    y0 = int(round(_C - _PS / 2.0)) + oy
    x0 = int(round(_C - _PS / 2.0)) + ox
    pa = a[y0:y0 + _PS, x0:x0 + _PS]
    pb = b[y0:y0 + _PS, x0:x0 + _PS]
    if pa.shape != (_PS, _PS) or pb.shape != (_PS, _PS):
        return None
    Fa = np.fft.fft2(pa * _HANN)
    Fb = np.fft.fft2(pb * _HANN)
    C = np.fft.fftshift(np.fft.ifft2(np.conj(Fa) * Fb).real)
    u, v, z, edge = _peak(C, 10)
    if edge:
        z *= 0.25
    q = float(np.clip((z - 3.0) / 12.0, 0.04, 1.0))
    return u, v, q


def _field(a, b):
    gu, gv = _coarse(a, b)
    pts = []
    us = []
    vs = []
    qs = []
    for oy in _OFF:
        for ox in _OFF:
            res = _patch(a, b, oy, ox)
            if res is None:
                continue
            u, v, q = res
            if not np.isfinite(u + v) or abs(u) > 10.5 or abs(v) > 10.5:
                continue
            pts.append((ox, oy))
            us.append(u)
            vs.append(v)
            qs.append(q)

    if len(pts) < 4:
        return gu, gv

    pts = np.asarray(pts, float)
    us = np.asarray(us, float)
    vs = np.asarray(vs, float)
    qs = np.asarray(qs, float)

    x = pts[:, 0] / 20.0
    y = pts[:, 1] / 20.0
    M = np.column_stack((np.ones(len(x)), x, y))
    distw = np.exp(-(pts[:, 0] ** 2 + pts[:, 1] ** 2) / (2.0 * 24.0 ** 2))
    base = np.maximum(qs * distw, 1e-6)

    # Very weak preference for the global vector if support is poor.
    dg = np.sqrt((us - gu) ** 2 + (vs - gv) ** 2)
    base *= 1.0 / (1.0 + (dg / 11.0) ** 4)

    w = base.copy()
    cu = np.array([gu, 0.0, 0.0])
    cv = np.array([gv, 0.0, 0.0])
    for _ in range(5):
        sw = np.sqrt(np.maximum(w, 0.0))
        A = M * sw[:, None]
        try:
            cu = np.linalg.lstsq(A, us * sw, rcond=None)[0]
            cv = np.linalg.lstsq(A, vs * sw, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        ru = us - M @ cu
        rv = vs - M @ cv
        r = np.sqrt(ru * ru + rv * rv)
        sc = max(1.4826 * float(np.median(r)), 0.28)
        hu = np.minimum(1.0, 1.8 * sc / (r + 1e-9))
        w = base * hu

    ok = np.isfinite(cu[0] + cv[0]) and abs(cu[0]) < 10.5 and abs(cv[0]) < 10.5
    if not ok:
        return gu, gv
    return float(cu[0]), float(cv[0])


def estimate(A, B, G):
    a = _prep(A, G)
    b = _prep(B, G)
    u1, v1 = _field(a, b)
    u2, v2 = _field(b, a)
    u = 0.5 * (u1 - u2)
    v = 0.5 * (v1 - v2)
    if not np.isfinite(u + v):
        return 0.0, 0.0
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))
