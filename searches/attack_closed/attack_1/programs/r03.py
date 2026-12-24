import numpy as np
from scipy import ndimage as nd
from scipy import signal

_N = 128
_C = 63.5
_R = 9
_W = 21
_H = _W // 2
_SIG = 5.0
_TW = np.ones((_N, _N), float)
_e = np.minimum(np.arange(_N), _N - 1 - np.arange(_N))
_t = np.clip(_e / 12.0, 0.0, 1.0)
_t = 0.5 - 0.5 * np.cos(np.pi * _t)
_TW = _t[:, None] * _t[None, :]
_WIN = np.exp(-((np.arange(_W) - _H)[:, None] ** 2 +
                (np.arange(_W) - _H)[None, :] ** 2) / (2.0 * _SIG * _SIG))


def _prep(A, G):
    D = np.asarray(A, float) - np.asarray(G, float)
    bg = nd.gaussian_filter(D, 5.0, mode='nearest')
    s = nd.gaussian_filter(D - bg, 0.6, mode='nearest')
    p = np.maximum(s, 0.0)
    return s, p


def _q3(l, c, r):
    den = l - 2.0 * c + r
    if den < -1e-12:
        return float(np.clip(0.5 * (l - r) / den, -0.9, 0.9))
    return 0.0


def _subfrac(C, j, i):
    Hh, Ww = C.shape
    dx = dy = 0.0
    ok = False
    if 1 <= j < Hh - 1 and 1 <= i < Ww - 1:
        base = float(C.min())
        mx = float(C[j, i])
        eps = max(1e-12, 1e-6 * max(mx - base, 0.0))
        D = C - base + eps
        wd = D[j - 1:j + 2, i - 1:i + 2]
        if np.all(wd > 0.0) and mx > base:
            z = np.log(wd)
            pts = []
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    x, y = float(ox), float(oy)
                    pts.append((1.0, x, y, x * x, y * y, x * y, z[oy + 1, ox + 1]))
            P = np.asarray(pts, float)
            try:
                co = np.linalg.lstsq(P[:, :6], P[:, 6], rcond=None)[0]
                _, bx, by, dxx, dyy, dxy = co
                hxx, hxy, hyy = 2.0 * dxx, dxy, 2.0 * dyy
                det = hxx * hyy - hxy * hxy
                if hxx < -1e-10 and det > 1e-10:
                    d = -np.linalg.solve(np.asarray([[hxx, hxy], [hxy, hyy]]),
                                         np.asarray([bx, by]))
                    if np.all(np.isfinite(d)) and abs(d[0]) < 0.9 and abs(d[1]) < 0.9:
                        dx, dy = float(d[0]), float(d[1])
                        ok = True
            except Exception:
                ok = False
        if not ok:
            dx = _q3(D[j, i - 1], D[j, i], D[j, i + 1])
            dy = _q3(D[j - 1, i], D[j, i], D[j + 1, i])
    return dx, dy


def _global_corr(P, Q):
    a = P * _TW
    b = Q * _TW
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(a)) * np.fft.fft2(b)).real)
    c0 = _N // 2
    R = 12
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    k = int(np.argmax(S))
    jj, ii = np.unravel_index(k, S.shape)
    j, i = jj + c0 - R, ii + c0 - R
    fx, fy = _subfrac(C, j, i)
    return float(i - c0 + fx), float(j - c0 + fy)


def _patch_corr(Ppos, Qpos, x0, y0):
    y1, y2 = y0 - _H - _R, y0 + _H + _R + 1
    x1, x2 = x0 - _H - _R, x0 + _H + _R + 1
    if y1 < 0 or x1 < 0 or y2 > _N or x2 > _N:
        return 0.0, 0.0, 0, 0, 0.0
    Qb = Qpos[y1:y2, x1:x2]
    Pp = Ppos[y0 - _H:y0 + _H + 1, x0 - _H:x0 + _H + 1] * _WIN
    C = signal.fftconvolve(Qb, Pp[::-1, ::-1], mode='valid')
    if C.size == 0:
        return 0.0, 0.0, 0, 0, 0.0
    k = int(np.argmax(C))
    jp, ip = np.unravel_index(k, C.shape)
    std = float(np.std(C))
    z = 0.0 if std < 1e-12 else float((C[jp, ip] - np.mean(C)) / std)
    if jp == 0 or jp == C.shape[0] - 1 or ip == 0 or ip == C.shape[1] - 1:
        z = 0.0
    fx, fy = _subfrac(C, jp, ip)
    ix, iy = ip - _R, jp - _R
    return float(ix + fx), float(iy + fy), int(ix), int(iy), z


def _measure(Ppos, Qpos):
    gu, gv = _global_corr(Ppos, Qpos)
    offs = (-12, -6, 0, 6, 12)
    samples = []
    for oy in offs:
        y0 = int(np.floor(_C + oy + 0.5))
        for ox in offs:
            x0 = int(np.floor(_C + ox + 0.5))
            u, v, ix, iy, z = _patch_corr(Ppos, Qpos, x0, y0)
            if z > 3.8 and np.all(np.isfinite([u, v])):
                samples.append((x0 - _C, y0 - _C, u, v, ix, iy, z))
    hetero = False
    if len(samples) >= 8:
        S = np.asarray(samples, float)
        du, dv = S[:, 2], S[:, 3]
        mu, mv = np.median(du), np.median(dv)
        dev = np.hypot(du - mu, dv - mv)
        rad = float(np.median(dev))
        q75 = float(np.percentile(dev, 75))
        cen = S[(np.abs(S[:, 0]) <= 8.5) & (np.abs(S[:, 1]) <= 8.5)]
        cdev = 0.0
        if len(cen) >= 3:
            cdu, cdv = np.median(cen[:, 2]), np.median(cen[:, 3])
            cdev = float(np.hypot(cdu - gu, cdv - gv))
        hetero = (rad > 0.55) or (q75 > 0.85) or (len(cen) >= 3 and cdev > 0.65)
    return gu, gv, samples, hetero


def _lk_refine(Ps, Qs, gy, gx, x0, y0, u0, v0, ix, iy):
    py0, px0 = y0 - _H, x0 - _H
    pp = Ps[py0:py0 + _W, px0:px0 + _W]
    pstd = float(np.std(pp))
    if not np.isfinite(pstd) or pstd < 1e-8:
        return u0, v0
    J, I = np.mgrid[0:_W, 0:_W].astype(float)
    fx, fy = u0, v0
    for _ in range(2):
        cy = py0 + J + fy
        cx = px0 + I + fx
        q = nd.map_coordinates(Qs, [cy, cx], order=1, mode='nearest')
        qx = nd.map_coordinates(gx, [cy, cx], order=1, mode='nearest')
        qy = nd.map_coordinates(gy, [cy, cx], order=1, mode='nearest')
        r = q - pp
        med = float(np.median(r))
        mad = 1.4826 * float(np.median(np.abs(r - med)))
        sc = max(mad, 0.05 * pstd, 1e-7)
        w = _WIN / (1.0 + (r / (4.0 * sc)) ** 2)
        hxx = float(np.sum(w * qx * qx))
        hxy = float(np.sum(w * qx * qy))
        hyy = float(np.sum(w * qy * qy))
        b0 = float(np.sum(w * qx * r))
        b1 = float(np.sum(w * qy * r))
        det = hxx * hyy - hxy * hxy
        tr = hxx + hyy
        if not np.isfinite(det) or det <= 1e-6 * max(tr * tr, 1e-12):
            break
        ux = -(hyy * b0 - hxy * b1) / det
        uy = -(-hxy * b0 + hxx * b1) / det
        if not (np.isfinite(ux) and np.isfinite(uy)):
            break
        ux = float(np.clip(ux, -0.5, 0.5))
        uy = float(np.clip(uy, -0.5, 0.5))
        fx += ux
        fy += uy
        fx = float(np.clip(fx, ix - 0.85, ix + 0.85))
        fy = float(np.clip(fy, iy - 0.85, iy + 0.85))
    return fx, fy


def _wls(M, y, w):
    sw = np.sqrt(np.maximum(w, 1e-12))
    A = M * sw[:, None]
    b = y * sw
    try:
        co = np.linalg.lstsq(A, b, rcond=None)[0]
    except Exception:
        return None
    return co if np.all(np.isfinite(co)) else None


def _local_fit(samples, Ps, Qs, gy, gx):
    pts = []
    for rx, ry, u, v, ix, iy, z in samples:
        ur, vr = _lk_refine(Ps, Qs, gy, gx, int(np.floor(_C + rx + 0.5)),
                            int(np.floor(_C + ry + 0.5)), u, v, ix, iy)
        if (not np.isfinite(ur)) or (not np.isfinite(vr)) or np.hypot(ur - u, vr - v) > 0.8:
            ur, vr = u, v
        pts.append((rx, ry, ur, vr, min(max(z - 3.0, 0.2), 10.0)))
    if len(pts) < 4:
        return None
    P = np.asarray(pts, float)
    x, y, u, v, q = P[:, 0], P[:, 1], P[:, 2], P[:, 3], P[:, 4]
    r2 = x * x + y * y
    M = np.column_stack([np.ones_like(x), x, y, 0.5 * x * x, x * y, 0.5 * y * y])
    w0 = q * np.exp(-r2 / (2.0 * 14.0 * 14.0))
    cu = _wls(M, u, w0)
    cv = _wls(M, v, w0)
    if cu is None or cv is None:
        return None
    pu = M @ cu
    pv = M @ cv
    res = np.hypot(pu - u, pv - v)
    med = float(np.median(res))
    if med < 0.5:
        if med > 0.0 and len(pts) >= 7:
            cap = max(0.30, 3.5 * med)
            fac = np.minimum(1.0, (cap / (res + 1e-9)) ** 2)
            w1 = w0 * fac
            cu2 = _wls(M, u, w1)
            cv2 = _wls(M, v, w1)
            if cu2 is not None and cv2 is not None:
                pu2 = M @ cu2
                pv2 = M @ cv2
                res2 = np.hypot(pu2 - u, pv2 - v)
                if float(np.median(res2)) <= med + 0.15:
                    cu, cv = cu2, cv2
                    pu, pv = pu2, pv2
                    res = res2
                    med = float(np.median(res))
        if med < 0.5:
            ou = float(cu[0])
            ov = float(cv[0])
            outer = np.sum(r2 > 64.0)
            if outer >= 4:
                tru = float(cu[3] + cu[5])
                trv = float(cv[3] + cv[5])
                corr = (4.125 - 0.5 * _SIG * _SIG)
                du = float(np.clip(corr * tru, -0.45, 0.45))
                dv = float(np.clip(corr * trv, -0.45, 0.45))
                ou += du
                ov += dv
            ou = float(np.clip(ou, np.min(u) - 0.7, np.max(u) + 0.7))
            ov = float(np.clip(ov, np.min(v) - 0.7, np.max(v) + 0.7))
            return ou, ov
    # discontinuous / unresolved field: local planar fit dominated by nearest samples
    L = np.column_stack([np.ones_like(x), x, y])
    wl = q * np.exp(-r2 / (2.0 * 7.0 * 7.0))
    lu = _wls(L, u, wl)
    lv = _wls(L, v, wl)
    if lu is None or lv is None:
        return None
    ou = float(np.clip(lu[0], np.min(u) - 0.5, np.max(u) + 0.5))
    ov = float(np.clip(lv[0], np.min(v) - 0.5, np.max(v) + 0.5))
    if not (np.isfinite(ou) and np.isfinite(ov)):
        return None
    return ou, ov


def estimate(A, B, G=None):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    if G is None:
        G = np.zeros_like(A)
    G = np.asarray(G, float)
    Ps, Ppos = _prep(A, G)
    Qs, Qpos = _prep(B, G)

    g1u, g1v, s1, h1 = _measure(Ppos, Qpos)
    g2u, g2v, s2, h2 = _measure(Qpos, Ppos)

    u = v = 0.0
    if h1 or h2:
        gyP, gxP = np.gradient(Ps)
        gyQ, gxQ = np.gradient(Qs)
        l1 = _local_fit(s1, Ps, Qs, gyQ, gxQ)
        l2 = _local_fit(s2, Qs, Ps, gyP, gxP)
        if l1 is not None and l2 is not None:
            u = 0.5 * (l1[0] - l2[0])
            v = 0.5 * (l1[1] - l2[1])
        else:
            u = 0.5 * (g1u - g2u)
            v = 0.5 * (g1v - g2v)
    else:
        u = 0.5 * (g1u - g2u)
        v = 0.5 * (g1v - g2v)

    if not (np.isfinite(u) and np.isfinite(v)):
        return 0.0, 0.0
    return float(np.clip(u, -12.0, 12.0)), float(np.clip(v, -12.0, 12.0))
