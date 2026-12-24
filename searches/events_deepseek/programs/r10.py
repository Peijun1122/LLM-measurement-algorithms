import numpy as np


_N = 96
_L = 24.0
_H = 2.0 * _L / _N
_KX = (2.0 * np.pi * np.fft.rfftfreq(_N, d=_H))[None, :]
_KY = (2.0 * np.pi * np.fft.fftfreq(_N, d=_H))[:, None]
_K2 = _KX * _KX + _KY * _KY
_G_COARSE = np.exp(-(_SIG_C := 3.2) ** 2 * _K2)
_R = _N // 2


def _taper(r, flat, outer):
    w = np.zeros_like(r)
    w[r <= flat] = 1.0
    m = (r > flat) & (r < outer)
    if np.any(m):
        q = (r[m] - flat) / (outer - flat)
        w[m] = 0.5 * (1.0 + np.cos(np.pi * q))
    return w


def _fallback(x, y, t):
    n = t.size
    if n < 4:
        return 0.0, 0.0
    tb = t.mean()
    tc = t - tb
    den = float(tc @ tc)
    if den <= 1e-18:
        return 0.0, 0.0
    u = float((tc @ x) / den)
    v = float((tc @ y) / den)
    if not np.isfinite(u):
        u = 0.0
    if not np.isfinite(v):
        v = 0.0
    return float(np.clip(u, -1000.0, 1000.0)), float(np.clip(v, -1000.0, 1000.0))


def _splat(X, Y, w, mask):
    I = np.zeros(_N * _N, dtype=np.float64)
    Xs = X[mask]
    Ys = Y[mask]
    ws = w[mask]
    if Xs.size == 0:
        return I.reshape(_N, _N)
    a = (Xs + _L) / _H
    b = (Ys + _L) / _H
    i = np.floor(a).astype(np.int64)
    j = np.floor(b).astype(np.int64)
    fa = a - i
    fb = b - j
    ok = (i >= 0) & (i < _N - 1) & (j >= 0) & (j < _N - 1)
    if not np.any(ok):
        return I.reshape(_N, _N)
    ii = i[ok]
    jj = j[ok]
    aa = fa[ok]
    bb = fb[ok]
    ww = ws[ok]
    k = jj * _N + ii
    I += np.bincount(k, ww * (1.0 - aa) * (1.0 - bb), minlength=_N * _N)
    I += np.bincount(k + 1, ww * aa * (1.0 - bb), minlength=_N * _N)
    I += np.bincount(k + _N, ww * (1.0 - aa) * bb, minlength=_N * _N)
    I += np.bincount(k + _N + 1, ww * aa * bb, minlength=_N * _N)
    return I.reshape(_N, _N)


def _parabolic(cm, c0, cp, den_guard=1e-30):
    den = cm + cp - 2.0 * c0
    if den >= -den_guard:
        return 0.0
    off = 0.5 * (cm - cp) / den
    if not np.isfinite(off):
        return 0.0
    return float(np.clip(off, -0.5, 0.5))


def _local(x, y, t, u, v, rad, flat, n_total):
    X = x - u * t
    Y = y - v * t
    rr = np.hypot(X, Y)
    w = _taper(rr, flat, rad)
    sel = w > 1.0e-4
    cnt = int(np.sum(sel))
    if cnt < 16:
        return None, cnt

    Xs = X[sel]
    Ys = Y[sel]
    ts = t[sel]
    ws = w[sel]

    early = ts < 0.0
    ne = int(np.sum(early))
    if ne < 6 or ts.size - ne < 6:
        tm = np.median(ts)
        early = ts < tm
        ne = int(np.sum(early))
        if ne < 4 or ts.size - ne < 4:
            return None, cnt

    Ie = _splat(Xs, Ys, ws, early)
    Il = _splat(Xs, Ys, ws, ~early)

    FE = np.fft.rfft2(Ie)
    FL = np.fft.rfft2(Il)
    cross = np.conj(FE) * FL

    Cc = np.fft.irfft2(cross * _G_COARSE, s=(_N, _N))
    Cc = np.fft.fftshift(Cc)

    lim = int(round(19.0 / _H))
    lim = min(lim, _R - 2)
    if lim < 2:
        return None, cnt

    sub = Cc[_R - lim:_R + lim + 1, _R - lim:_R + lim + 1]
    py, px = np.unravel_index(int(np.argmax(sub)), sub.shape)
    kx = px - lim
    ky = py - lim

    if cnt >= 55:
        if cnt >= 600:
            sigf = 1.55
        elif cnt >= 300:
            sigf = 1.75
        elif cnt >= 140:
            sigf = 2.00
        else:
            sigf = 2.30
        Gf = np.exp(-(sigf * sigf) * _K2)
        Cf = np.fft.irfft2(cross * Gf, s=(_N, _N))
        Cf = np.fft.fftshift(Cf)

        rad_i = max(3, int(round(5.0 / _H)))
        dxs = np.arange(-rad_i, rad_i + 1)
        xs_idx = (_R + kx + dxs) % _N
        ys_idx = (_R + ky + dxs) % _N
        subf = Cf[np.ix_(ys_idx, xs_idx)]
        fy, fx = np.unravel_index(int(np.argmax(subf)), subf.shape)
        kx = kx + int(dxs[fx])
        ky = ky + int(dxs[fy])

        row = (_R + ky) % _N
        col = (_R + kx) % _N
        c0 = Cf[row, col]
        cxm = Cf[row, (col - 1) % _N]
        cxp = Cf[row, (col + 1) % _N]
        cym = Cf[(row - 1) % _N, col]
        cyp = Cf[(row + 1) % _N, col]
        ox = _parabolic(cxm, c0, cxp)
        oy = _parabolic(cym, c0, cyp)
    else:
        row = (_R + ky) % _N
        col = (_R + kx) % _N
        c0 = Cc[row, col]
        cxm = Cc[row, (col - 1) % _N]
        cxp = Cc[row, (col + 1) % _N]
        cym = Cc[(row - 1) % _N, col]
        cyp = Cc[(row + 1) % _N, col]
        ox = _parabolic(cxm, c0, cxp)
        oy = _parabolic(cym, c0, cyp)

    sx = (kx + ox) * _H
    sy = (ky + oy) * _H

    we = ws[early]
    wl = ws[~early]
    se = float(we.sum())
    sl = float(wl.sum())
    if se <= 1e-12 or sl <= 1e-12:
        return None, cnt
    tE = float((we @ ts[early]) / se)
    tL = float((wl @ ts[~early]) / sl)
    dt = tL - tE
    if dt < 0.003:
        return None, cnt

    du = sx / dt
    dv = sy / dt
    if not (np.isfinite(du) and np.isfinite(dv)):
        return None, cnt

    nrm = np.hypot(du, dv)
    if nrm > 1100.0:
        du *= 1100.0 / nrm
        dv *= 1100.0 / nrm

    return (du, dv), cnt


def estimate(x, y, t, p):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    t = np.asarray(t, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()

    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(t) & np.isfinite(p)
    x = x[m]
    y = y[m]
    t = t[m]
    n = t.size

    if n < 8:
        return _fallback(x, y, t)

    # Exactly equivariant full-patch pilot.
    u, v = _fallback(x, y, t)
    if n < 45:
        return u, v

    # Broad first residual registration; covers large pilot errors and
    # different velocities within the patch.
    res, cnt = _local(x, y, t, u, v, 18.2, 11.8, n)
    if res is not None and cnt >= 20:
        du, dv = res
        step = np.hypot(du, dv)
        if step > 800.0:
            du *= 800.0 / step
            dv *= 800.0 / step
        u += 0.9 * du
        v += 0.9 * dv

    # Iterative centre-worldline refinement with adaptive support.
    for it in range(3):
        speed = np.hypot(u, v)
        if speed < 45.0:
            rad = 15.5
            flat = 9.4
        elif speed < 120.0:
            rad = 14.0
            flat = 8.6
        else:
            rad = 12.2
            flat = 7.3

        if n < 1400:
            rad += 0.8
            flat += 0.3
        if n < 800:
            rad += 0.8
            flat += 0.3
        rad = min(rad, 16.8)
        flat = min(flat, max(3.0, rad - 2.5))

        res, cnt = _local(x, y, t, u, v, rad, flat, n)
        if (res is None or cnt < 36) and rad < 17.8:
            rad2 = min(rad + 2.0, 18.0)
            flat2 = min(flat + 1.0, rad2 - 2.0)
            res, cnt = _local(x, y, t, u, v, rad2, flat2, n)

        if res is None or cnt < 16:
            break

        du, dv = res
        step = np.hypot(du, dv)
        if step > 550.0:
            du *= 550.0 / step
            dv *= 550.0 / step

        damp = 0.88 if it == 0 else (0.78 if it == 1 else 0.68)
        u += damp * du
        v += damp * dv

        if not (np.isfinite(u) and np.isfinite(v)):
            return _fallback(x, y, t)
        if np.hypot(du, dv) < 0.7 and it >= 1:
            break

    if not (np.isfinite(u) and np.isfinite(v)):
        return _fallback(x, y, t)
    return float(np.clip(u, -1000.0, 1000.0)), float(np.clip(v, -1000.0, 1000.0))
