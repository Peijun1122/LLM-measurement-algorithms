import numpy as np
from scipy import ndimage as nd


_C = 63.5
_MAX_SHIFT = 8.6


def _offset_arr(l, c, r):
    l = np.asarray(l, float)
    c = np.asarray(c, float)
    r = np.asarray(r, float)
    eps = 1e-7

    ll = np.log(np.maximum(l, eps))
    lc = np.log(np.maximum(c, eps))
    lr = np.log(np.maximum(r, eps))
    den = 2.0 * lc - ll - lr
    ok_log = (l > eps) & (c > eps) & (r > eps) & (den > 1e-10)
    off_log = np.where(ok_log, 0.5 * (lr - ll) / np.where(ok_log, den, 1.0), 0.0)

    d2 = l - 2.0 * c + r
    ok_par = (~ok_log) & (d2 < -1e-10)
    off_par = np.where(ok_par, 0.5 * (l - r) / np.where(ok_par, d2, -1.0), 0.0)

    off = np.where(ok_log, off_log, off_par)
    return np.clip(off, -0.5, 0.5)


def _detect(img):
    s = nd.gaussian_filter(img, 0.80, mode='nearest')
    med = float(np.median(s))
    mad = float(np.median(np.abs(s - med))) * 1.4826
    if not np.isfinite(mad) or mad < 1e-10:
        return np.zeros((0, 2), float), np.zeros(0, float)

    mx = nd.maximum_filter(s, size=3, mode='nearest')
    mask = (s == mx) & (s > med + 2.55 * mad)
    mask[:4, :] = False
    mask[-4:, :] = False
    mask[:, :4] = False
    mask[:, -4:] = False

    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros((0, 2), float), np.zeros(0, float)

    amp = (s[ys, xs] - med) / mad
    if ys.size > 3600:
        keep = np.argpartition(amp, -3600)[-3600:]
        ys, xs, amp = ys[keep], xs[keep], amp[keep]

    v = s - med
    lx = v[ys, xs - 1]
    cx = v[ys, xs]
    rx = v[ys, xs + 1]
    ly = v[ys - 1, xs]
    cy = v[ys, xs]
    ry = v[ys + 1, xs]
    dx = _offset_arr(lx, cx, rx)
    dy = _offset_arr(ly, cy, ry)

    pos = np.column_stack((ys.astype(float) + dy, xs.astype(float) + dx))
    return pos, amp


def _fft_shift(a, b):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    r2 = (X - _C) ** 2 + (Y - _C) ** 2
    w = np.exp(-r2 / (2.0 * 18.0 ** 2))
    aa = a * w
    bb = b * w
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    c0 = n // 2
    R = int(np.ceil(_MAX_SHIFT))
    c0 = min(max(c0, R + 2), n - R - 3)
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    j, i = np.unravel_index(int(np.argmax(S)), S.shape)
    py = c0 - R + j
    px = c0 - R + i
    py = int(np.clip(py, 2, n - 3))
    px = int(np.clip(px, 2, n - 3))

    sx = _offset_arr(
        np.array([C[py, px - 1]]), np.array([C[py, px]]),
        np.array([C[py, px + 1]])
    )[0]
    sy = _offset_arr(
        np.array([C[py - 1, px]]), np.array([C[py, px]]),
        np.array([C[py + 1, px]])
    )[0]
    u = float((px - n // 2) + sx)
    v = float((py - n // 2) + sy)
    return float(np.clip(u, -9.5, 9.5)), float(np.clip(v, -9.5, 9.5))


def _fit_local(px, py, du, dv, w, sigma, hough_u, hough_v):
    if px.size < 4:
        return hough_u, hough_v

    x = (px - _C) / sigma
    y = (py - _C) / sigma
    sel = (np.abs(x) < 4.0) & (np.abs(y) < 4.0)
    if np.sum(sel) < 4:
        return hough_u, hough_v
    x, y, du, dv, w = x[sel], y[sel], du[sel], dv[sel], w[sel]
    n = x.size

    if n >= 16:
        J = np.column_stack((np.ones(n), x, y, x * x, x * y, y * y))
        deg = 2
    elif n >= 6:
        J = np.column_stack((np.ones(n), x, y))
        deg = 1
    else:
        return hough_u, hough_v

    wm = float(np.mean(w)) + 1e-12
    wfit = w / wm
    cu = np.zeros(J.shape[1])
    cv = np.zeros(J.shape[1])

    for it in range(5):
        H = J.T @ (J * wfit[:, None])
        ridge = 1e-7 * float(np.trace(H)) / max(1, H.shape[0]) + 1e-12
        H = H + np.eye(H.shape[0]) * ridge
        try:
            cu = np.linalg.solve(H, J.T @ (wfit * du))
            cv = np.linalg.solve(H, J.T @ (wfit * dv))
        except np.linalg.LinAlgError:
            cu = np.linalg.lstsq(H, J.T @ (wfit * du), rcond=None)[0]
            cv = np.linalg.lstsq(H, J.T @ (wfit * dv), rcond=None)[0]

        ru = du - J @ cu
        rv = dv - J @ cv
        rr = np.hypot(ru, rv)
        sc = float(np.median(rr)) + 0.08

        if it < 2:
            rob = 1.0 / (1.0 + (rr / (2.6 * sc)) ** 2)
        else:
            cut = 3.8 * sc
            t = rr / cut
            rob = np.where(t < 1.0, (1.0 - t * t) ** 2, 0.002)
        wfit = (w / wm) * rob

    if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
        return hough_u, hough_v

    if deg == 2:
        c2 = 8.25 / (sigma * sigma)
        ue = float(cu[0] + (cu[3] + cu[5]) * c2)
        ve = float(cv[0] + (cv[3] + cv[5]) * c2)
    else:
        ue = float(cu[0])
        ve = float(cv[0])

    if abs(ue - hough_u) > 3.0 or abs(ve - hough_v) > 3.0:
        return hough_u, hough_v

    alpha = float(np.clip((n - 4.0) / 12.0, 0.0, 1.0))
    return alpha * ue + (1.0 - alpha) * hough_u, alpha * ve + (1.0 - alpha) * hough_v


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)
    n = A.shape[0]

    # Camera-side structure removal and slow illumination removal.
    a = A - G
    b = B - G
    a = a - nd.gaussian_filter(a, 7.0, mode='nearest')
    b = b - nd.gaussian_filter(b, 7.0, mode='nearest')
    a -= float(np.median(a))
    b -= float(np.median(b))

    sca = float(np.sqrt(np.mean(a * a) + 1e-20))
    scb = float(np.sqrt(np.mean(b * b) + 1e-20))
    if not np.isfinite(sca) or not np.isfinite(scb) or sca < 1e-10 or scb < 1e-10:
        return 0.0, 0.0
    a_s = a / sca
    b_s = b / scb

    pa, _ = _detect(a_s)
    pb, _ = _detect(b_s)
    if pa.shape[0] < 2 or pb.shape[0] < 2:
        return _fft_shift(a, b)

    # Local detection density near the centre sets an adaptive spatial scale.
    ra = np.hypot(pa[:, 0] - _C, pa[:, 1] - _C)
    near = np.sum(ra < 46.0)
    rho = max(near / (np.pi * 46.0 * 46.0), 2.0e-4)
    sigma = float(np.clip(np.sqrt(14.0 / (2.0 * np.pi * rho)), 5.5, 21.0))
    RA = float(np.clip(3.25 * sigma, 18.0, 55.0))

    ra2 = (pa[:, 0] - _C) ** 2 + (pa[:, 1] - _C) ** 2
    selA = ra2 <= RA * RA
    if np.sum(selA) < 3:
        return _fft_shift(a, b)
    ax = pa[selA, 1]
    ay = pa[selA, 0]
    wa = np.exp(-ra2[selA] / (2.0 * sigma * sigma))

    rb2 = (pb[:, 0] - _C) ** 2 + (pb[:, 1] - _C) ** 2
    selB = rb2 <= (RA + 9.5) ** 2
    if np.sum(selB) < 2:
        return _fft_shift(a, b)
    bx = pb[selB, 1]
    by = pb[selB, 0]

    du_l = []
    dv_l = []
    w_l = []
    ax_l = []
    ay_l = []

    for i in range(ax.size):
        dx = bx - ax[i]
        dy = by - ay[i]
        m = (np.abs(dx) <= _MAX_SHIFT) & (np.abs(dy) <= _MAX_SHIFT)
        j = np.nonzero(m)[0]
        if j.size:
            du_l.append(dx[j])
            dv_l.append(dy[j])
            w_l.append(np.full(j.size, wa[i], float))
            ax_l.append(np.full(j.size, ax[i], float))
            ay_l.append(np.full(j.size, ay[i], float))

    if not du_l:
        return _fft_shift(a, b)

    du = np.concatenate(du_l)
    dv = np.concatenate(dv_l)
    pw = np.concatenate(w_l)
    pax = np.concatenate(ax_l)
    pay = np.concatenate(ay_l)

    # Hough voting in displacement space.  Random candidate pairs form a
    # nearly uniform background; genuine matched particles form local peaks.
    nb = 86
    edges = np.linspace(-_MAX_SHIFT, _MAX_SHIFT, nb + 1)
    H, _, _ = np.histogram2d(du, dv, bins=[edges, edges], weights=pw)
    Hs = nd.gaussian_filter(H, 0.90, mode='constant')

    total_w = float(np.sum(pw))
    sum_w2 = float(np.sum(pw * pw))
    bg = total_w / float(H.size)
    sig_bg = np.sqrt(max(sum_w2, 1e-12) / float(H.size) * 0.10) + 1e-10
    peak = float(np.max(Hs))
    peak_amp = peak - bg

    if peak <= bg + 3.0 * sig_bg:
        return _fft_shift(a, b)

    thr = bg + max(3.0 * sig_bg, 0.03 * peak_amp)
    core = Hs > thr
    mask = nd.binary_dilation(core, iterations=2)
    res = np.where(mask, np.maximum(Hs - bg, 0.0), 0.0)
    mass = float(np.sum(res))
    if not np.isfinite(mass) or mass <= 1e-12:
        return _fft_shift(a, b)

    centers = 0.5 * (edges[:-1] + edges[1:])
    u_h = float(np.sum(res * centers[:, None]) / mass)
    v_h = float(np.sum(res * centers[None, :]) / mass)

    # Keep particle pairs whose displacement falls on a significant Hough mode.
    ix = np.floor((du + _MAX_SHIFT) / (2.0 * _MAX_SHIFT) * nb).astype(int)
    iy = np.floor((dv + _MAX_SHIFT) / (2.0 * _MAX_SHIFT) * nb).astype(int)
    ix = np.clip(ix, 0, nb - 1)
    iy = np.clip(iy, 0, nb - 1)
    hv = Hs[ix, iy]
    keep = hv > thr

    if np.sum(keep) < 7:
        keep = (hv > bg + 1.2 * sig_bg) & mask[ix, iy]

    if np.sum(keep) >= 5:
        ratio = np.clip((hv[keep] - bg) / max(peak_amp, 1e-12), 0.08, 1.0)
        fitw = pw[keep] * ratio
        u_fin, v_fin = _fit_local(
            pax[keep], pay[keep], du[keep], dv[keep], fitw,
            sigma, u_h, v_h
        )
    else:
        u_fin, v_fin = u_h, v_h

    return float(np.clip(u_fin, -9.5, 9.5)), float(np.clip(v_fin, -9.5, 9.5))
