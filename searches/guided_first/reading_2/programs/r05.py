import numpy as np
from scipy import ndimage as nd

_C = 63.5
_SIG = 9.0
_SIG2 = _SIG * _SIG
_MEAN_X2 = 8.25

# 2-D quadratic basis on a 3x3 neighbourhood: 1, x, y, x^2, xy, y^2
def _make_pinv():
    rows = []
    for y in (-1.0, 0.0, 1.0):
        for x in (-1.0, 0.0, 1.0):
            rows.append([1.0, x, y, x * x, x * y, y * y])
    return np.linalg.pinv(np.asarray(rows, dtype=float))
_PINV = _make_pinv()


def _subpix(C, y, x):
    patch = C[y - 1:y + 2, x - 1:x + 2]
    if patch.shape != (3, 3):
        return 0.0, 0.0
    c = _PINV @ patch.ravel()
    h11 = 2.0 * c[3]
    h12 = c[4]
    h22 = 2.0 * c[5]
    det = h11 * h22 - h12 * h12
    if abs(det) < 1e-10:
        return 0.0, 0.0
    dx = -(h22 * c[1] - h12 * c[2]) / det
    dy = -(-h12 * c[1] + h11 * c[2]) / det
    if not np.isfinite(dx) or not np.isfinite(dy):
        return 0.0, 0.0
    return float(np.clip(dx, -0.7, 0.7)), float(np.clip(dy, -0.7, 0.7))


def _prep(F, G):
    d = F - G
    s = nd.gaussian_filter(d, 0.7, mode='nearest') - nd.gaussian_filter(d, 2.6, mode='nearest')
    med = float(np.median(s))
    mad = 1.4826 * float(np.median(np.abs(s - med))) + 1e-12
    return np.maximum(s - med - 0.18 * mad, 0.0)


def _make_masks():
    Y, X = np.mgrid[:128, :128].astype(float)
    out = []
    offs = (-12.0, -6.0, 0.0, 6.0, 12.0)
    for oy in offs:
        for ox in offs:
            if ox * ox + oy * oy > 13.5 * 13.5:
                continue
            x0 = _C + ox
            y0 = _C + oy
            w = np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2.0 * _SIG2))
            out.append((ox, oy, w))
    return out


def _core(fa, fb, masks):
    # Correlate each A patch with the whole B image, so B needs no local taper.
    fb0 = fb - float(fb.mean())
    if float(np.max(np.abs(fb0))) < 1e-12:
        return None
    FB = np.fft.fft2(fb0)

    samples_x = []
    samples_y = []
    samples_u = []
    samples_v = []
    samples_w = []

    R = 10
    cidx = 64

    for ox, oy, w in masks:
        mloc = float((fa * w).sum() / (float(w.sum()) + 1e-12))
        aw = (fa - mloc) * w
        energy = float(np.sqrt((aw * aw).sum()))
        if energy < 1e-10:
            continue

        C = np.fft.fftshift(
            np.fft.ifft2(np.conj(np.fft.fft2(aw)) * FB).real
        ) / (energy + 1e-12)

        sub = C[cidx - R:cidx + R + 1, cidx - R:cidx + R + 1]
        sub = sub.copy()
        sub[0, :] = sub[1, :] = sub[-1, :] = sub[-2, :] = 0.0
        sub[:, 0] = sub[:, 1] = sub[:, -1] = sub[:, -2] = 0.0

        med = float(np.median(sub))
        mad = 1.4826 * float(np.median(np.abs(sub - med))) + 1e-12
        S = nd.gaussian_filter(sub, 0.55, mode='nearest')
        peak_max = float(S.max()) - med
        if peak_max <= 0.0:
            continue

        mx = nd.maximum_filter(S, size=5, mode='nearest')
        yy, xx = np.where(S == mx)
        if len(yy) == 0:
            continue

        vals = S[yy, xx]
        order = np.argsort(vals)[::-1]
        chosen = []
        best_val = float(vals[order[0]])

        for k in order:
            j = int(yy[k])
            i = int(xx[k])
            val = float(vals[k])
            du_abs = (i - R)
            dv_abs = (j - R)
            if du_abs * du_abs + dv_abs * dv_abs > 9.6 * 9.6:
                continue
            if len(chosen) > 0 and val < 0.30 * best_val:
                continue
            if len(chosen) > 0 and val < med + 2.5 * mad:
                continue
            if any((i - qi) ** 2 + (j - qj) ** 2 < 2.3 * 2.3 for qi, qj, _ in chosen):
                continue
            chosen.append((i, j, val))
            if len(chosen) >= 3:
                break

        if not chosen:
            continue

        us = []
        vs = []
        amps = []
        for i, j, val in chosen:
            amp = max(val - med, 0.0)
            if amp <= 0.0:
                continue
            cy = cidx - R + j
            cx = cidx - R + i
            dx, dy = _subpix(C, cy, cx)
            us.append((i - R) + dx)
            vs.append((j - R) + dy)
            amps.append(amp)

        if not amps:
            continue

        amps = np.asarray(amps, dtype=float)
        us = np.asarray(us, dtype=float)
        vs = np.asarray(vs, dtype=float)
        sa = float(amps.sum()) + 1e-12
        u_i = float((amps * us).sum() / sa)
        v_i = float((amps * vs).sum() / sa)

        best_amp = max(best_val - med, 0.0)
        psr = best_amp / (mad + 1e-12)
        psr = float(np.clip(psr, 1.0, 20.0))
        q = float(np.sqrt(energy) * best_amp * psr)
        if q <= 0.0 or not np.isfinite(q):
            continue
        q *= float(np.exp(-(ox * ox + oy * oy) / (2.0 * 20.0 * 20.0)))

        samples_x.append(ox)
        samples_y.append(oy)
        samples_u.append(u_i)
        samples_v.append(v_i)
        samples_w.append(q)

    n = len(samples_x)
    if n == 0:
        return None

    x = np.asarray(samples_x, dtype=float) / 10.0
    y = np.asarray(samples_y, dtype=float) / 10.0
    u = np.asarray(samples_u, dtype=float)
    v = np.asarray(samples_v, dtype=float)
    wbase = np.asarray(samples_w, dtype=float)
    wbase = wbase / (float(np.mean(wbase)) + 1e-12)

    if n >= 10:
        X = np.column_stack((np.ones(n), x, y, x * x, x * y, y * y))
        k = 6
        reg = np.array([0.0, 0.003, 0.003, 0.07, 0.07, 0.07], dtype=float)
        quadratic = True
    elif n >= 4:
        X = np.column_stack((np.ones(n), x, y))
        k = 3
        reg = np.array([0.0, 0.004, 0.004], dtype=float)
        quadratic = False
    else:
        sw = float(wbase.sum()) + 1e-12
        return (float((wbase * u).sum() / sw),
                float((wbase * v).sum() / sw))

    au = np.zeros(k, dtype=float)
    av = np.zeros(k, dtype=float)
    au[0] = float((wbase * u).sum() / (float(wbase.sum()) + 1e-12))
    av[0] = float((wbase * v).sum() / (float(wbase.sum()) + 1e-12))
    pu = np.full(n, au[0], dtype=float)
    pv = np.full(n, av[0], dtype=float)

    for _ in range(6):
        ru = u - pu
        rv = v - pv
        r = np.sqrt(ru * ru + rv * rv)
        scale = max(1.4826 * float(np.median(r)), 0.07)
        rob = 1.0 / (1.0 + (r / (2.3 * scale)) ** 2)
        w = wbase * rob
        sw = float(w.sum()) + 1e-12

        Xw = X * w[:, None]
        H = X.T @ Xw
        H += np.eye(k) * (reg * sw)[None, :]
        bu = Xw.T @ u
        bv = Xw.T @ v

        try:
            au = np.linalg.solve(H, bu)
            av = np.linalg.solve(H, bv)
        except np.linalg.LinAlgError:
            au = np.linalg.lstsq(H, bu, rcond=None)[0]
            av = np.linalg.lstsq(H, bv, rcond=None)[0]

        pu = X @ au
        pv = X @ av

    u0 = float(au[0])
    v0 = float(av[0])

    if quadratic:
        # The A-patch Gaussian window averages a quadratic field over variance SIG^2.
        # Remove that blur, then apply the central 10x10 pixel mean second moment.
        fac = (_MEAN_X2 - _SIG2) / 100.0
        cu = float(np.clip(fac * (au[3] + au[5]), -1.0, 1.0))
        cv = float(np.clip(fac * (av[3] + av[5]), -1.0, 1.0))
        u0 += cu
        v0 += cv

    u0 = float(np.clip(u0, -9.0, 9.0))
    v0 = float(np.clip(v0, -9.0, 9.0))
    return u0, v0


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    fa = _prep(A, G)
    fb = _prep(B, G)
    masks = _make_masks()

    r1 = _core(fa, fb, masks)
    r2 = _core(fb, fa, masks)

    if r1 is None and r2 is None:
        return 0.0, 0.0
    if r1 is None:
        return float(-r2[0]), float(-r2[1])
    if r2 is None:
        return float(r1[0]), float(r1[1])

    return 0.5 * float(r1[0] - r2[0]), 0.5 * float(r1[1] - r2[1])
