import numpy as np
from scipy import ndimage as nd


def _make_window(n, sigma):
    yy, xx = np.mgrid[:n, :n].astype(float)
    c = (n - 1) * 0.5
    r = np.hypot(xx - c, yy - c)
    w = np.exp(-(r * r) / (2.0 * sigma * sigma))
    # smooth radial taper to zero before the patch boundary
    edge0 = n * 0.5 - 5.0
    edge1 = n * 0.5 - 1.5
    t = np.clip((r - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    w *= 0.5 * (1.0 + np.cos(np.pi * t))
    return w


_WIN32 = _make_window(32, 5.2)
_WIN128 = _make_window(128, 20.0)


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    ra = A - G
    rb = B - G
    sa = nd.gaussian_filter(ra, 0.75, mode='nearest') - nd.gaussian_filter(ra, 2.8, mode='nearest')
    sb = nd.gaussian_filter(rb, 0.75, mode='nearest') - nd.gaussian_filter(rb, 2.8, mode='nearest')
    both = np.concatenate((sa.ravel(), sb.ravel()))
    med = float(np.median(both))
    sa -= med
    sb -= med
    mad = 1.4826 * float(np.median(np.abs(both - med)))
    if mad < 1e-7:
        mad = float(np.std(both)) + 1e-7
    sa = np.clip(sa / mad, -12.0, 12.0)
    sb = np.clip(sb / mad, -12.0, 12.0)
    return sa, sb


def _phase_patch(sa, sb, yc, xc, n, win, R):
    h = n // 2
    y0 = yc - h
    x0 = xc - h
    if y0 < 0 or x0 < 0 or y0 + n > sa.shape[0] or x0 + n > sa.shape[1]:
        return None

    pa = sa[y0:y0 + n, x0:x0 + n]
    pb = sb[y0:y0 + n, x0:x0 + n]
    sw = float(win.sum()) + 1e-12
    ma = float(np.sum(win * pa) / sw)
    mb = float(np.sum(win * pb) / sw)
    a = (pa - ma) * win
    b = (pb - mb) * win
    if float(np.sum(a * a)) < 1e-8 or float(np.sum(b * b)) < 1e-8:
        return None

    FA = np.fft.fft2(a)
    FB = np.fft.fft2(b)
    P = np.conj(FA) * FB
    absP = np.abs(P)
    scale = float(np.mean(absP)) + 1e-12
    beta = 0.08 * scale

    # Partial whitening: strong spectral lines become phase-like, while
    # low-SNR frequencies remain amplitude-suppressed.
    Pw = P / ((absP + beta) ** 0.75 + 1e-12)

    C = np.fft.ifft2(Pw).real
    Csh = np.fft.fftshift(C)
    mid = n // 2
    j0 = mid - R
    j1 = mid + R + 1
    Psearch = Csh[j0:j1, j0:j1]
    jj, ii = np.unravel_index(np.argmax(Psearch), Psearch.shape)
    j = j0 + int(jj)
    i = j0 + int(ii)
    dy_int = j - mid
    dx_int = i - mid
    peak = float(Csh[j, i])

    mask = np.ones((n, n), bool)
    ya = max(0, j - 3)
    yb = min(n, j + 4)
    xa = max(0, i - 3)
    xb = min(n, i + 4)
    mask[ya:yb, xa:xb] = False
    outv = Csh[mask]
    mean_out = float(np.mean(outv))
    std_out = float(np.std(outv)) + 1e-12
    snr = (peak - mean_out) / std_out
    prom = (peak - float(np.max(outv))) / std_out

    # Exact continuous evaluation of the periodic correlation near the peak.
    nf = 17
    offs = np.linspace(-1.0, 1.0, nf)
    yvals = dy_int + offs
    xvals = dx_int + offs
    k = np.arange(n, dtype=float)
    Ey = np.exp(2j * np.pi * yvals[:, None] * k[None, :] / n)
    Ex = np.exp(2j * np.pi * xvals[:, None] * k[None, :] / n)
    V = (Ey @ Pw @ Ex.T).real / (n * n)
    qy, qx = np.unravel_index(np.argmax(V), V.shape)
    if 0 < qy < nf - 1:
        fy = _p3(V[qy - 1, qx], V[qy, qx], V[qy + 1, qx])
    else:
        fy = 0.0
    if 0 < qx < nf - 1:
        fx = _p3(V[qy, qx - 1], V[qy, qx], V[qy, qx + 1])
    else:
        fx = 0.0
    step = 2.0 / (nf - 1)
    dy = float(yvals[qy] + step * fy)
    dx = float(xvals[qx] + step * fx)

    if not (np.isfinite(dx) and np.isfinite(dy)):
        return None
    if abs(dx) > R + 0.9 or abs(dy) > R + 0.9:
        return None
    return dx, dy, float(snr), float(prom)


def _fit_component(D, z, base, deg):
    w = base.copy()
    coef = np.zeros(D.shape[1], float)
    for _ in range(4):
        H = D.T @ (D * w[:, None])
        tr = max(float(np.trace(H)), 1e-9)
        if deg == 2:
            reg = np.zeros(D.shape[1])
            reg[3:] = 0.020 * tr
            H = H + np.diag(reg + 1e-7 * tr)
        elif deg == 1:
            H = H + np.eye(D.shape[1]) * (1e-6 * tr)
        else:
            H = H + np.eye(1) * 1e-9
        rhs = D.T @ (w * z)
        try:
            coef = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(H, rhs, rcond=None)[0]
        res = z - D @ coef
        sc = 1.4826 * float(np.median(np.abs(res - np.median(res)))) + 0.035
        lim = 3.0 * sc
        rw = np.ones_like(res)
        big = np.abs(res) > lim
        rw[big] = (lim / (np.abs(res[big]) + 1e-9)) ** 2
        w = base * rw
    return coef


def _fit_and_center(nodes):
    xr = np.asarray([q[0] for q in nodes], float)
    yr = np.asarray([q[1] for q in nodes], float)
    zu = np.asarray([q[2] for q in nodes], float)
    zv = np.asarray([q[3] for q in nodes], float)
    base = np.asarray([q[4] for q in nodes], float)

    base = base * np.exp(-(xr * xr + yr * yr) / (2.0 * 11.5 * 11.5))
    mx = float(base.max()) + 1e-15
    base = base / mx

    m = len(xr)
    scale = 10.0
    X = xr / scale
    Y = yr / scale
    if m >= 9:
        deg = 2
        D = np.stack([np.ones(m), X, Y, X * X, X * Y, Y * Y], axis=1)
    elif m >= 4:
        deg = 1
        D = np.stack([np.ones(m), X, Y], axis=1)
    else:
        deg = 0
        D = np.ones((m, 1), float)

    cu = _fit_component(D, zu, base, deg)
    cv = _fit_component(D, zv, base, deg)
    if deg == 2:
        m2 = 8.25 / (scale * scale)
        u0 = float(cu[0] + (cu[3] + cu[5]) * m2)
        v0 = float(cv[0] + (cv[3] + cv[5]) * m2)
    else:
        u0 = float(cu[0])
        v0 = float(cv[0])
    return u0, v0


def estimate(A, B, G):
    sa, sb = _prep(A, B, G)
    c0 = 63.5
    offs = (-12, -6, 0, 6, 12)
    R = 10

    raw = []
    for oy in offs:
        for ox in offs:
            yc = 64 + oy
            xc = 64 + ox
            res = _phase_patch(sa, sb, yc, xc, 32, _WIN32, R)
            if res is None:
                continue
            dx, dy, snr, prom = res
            # Block center is yc-0.5 = 63.5+oy, exactly c0+oy.
            raw.append((float(ox), float(oy), dx, dy, snr, prom))

    def collect(snr_min, prom_min):
        out = []
        for ox, oy, dx, dy, snr, prom in raw:
            if snr > snr_min and prom > prom_min and np.hypot(dx, dy) < 9.6:
                conf = max(snr - 2.8, 0.2) ** 2 * max(prom, 0.1)
                out.append((ox, oy, dx, dy, conf))
        return out

    nodes = collect(3.6, 0.35)
    if len(nodes) < 4:
        nodes = collect(3.1, 0.12)

    if len(nodes) >= 3:
        u0, v0 = _fit_and_center(nodes)
    else:
        res = _phase_patch(sa, sb, 64, 64, 128, _WIN128, 11)
        if res is None:
            return 0.0, 0.0
        u0, v0 = res[0], res[1]

    if not (np.isfinite(u0) and np.isfinite(v0)) or np.hypot(u0, v0) > 9.8:
        res = _phase_patch(sa, sb, 64, 64, 128, _WIN128, 11)
        if res is None:
            return 0.0, 0.0
        u0, v0 = res[0], res[1]

    return float(u0), float(v0)
