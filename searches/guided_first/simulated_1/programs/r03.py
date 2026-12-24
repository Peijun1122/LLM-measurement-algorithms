import numpy as np
from scipy import ndimage as nd

CX = CY = 63.5
R = 9
M = 48


def _prep(I, G):
    d = np.asarray(I, float) - np.asarray(G, float)
    d = d - nd.gaussian_filter(d, 3.5)
    return np.maximum(d, 0.0)


def _choose_w(PA):
    S = nd.gaussian_filter(PA, 0.6)
    med = np.median(S)
    sig = 1.4826 * np.median(np.abs(S - med)) + 1e-9
    mx = nd.maximum_filter(S, size=3, mode='nearest')
    ys, xs = np.where((S == mx) & (S > med + 3.0 * sig))
    keep = (xs >= 2) & (xs <= 125) & (ys >= 2) & (ys <= 125)
    ys, xs = ys[keep], xs[keep]
    r2 = (xs - CX) ** 2 + (ys - CY) ** 2
    cnt = int(np.sum(r2 <= 50.0 * 50.0))
    dens = cnt / 78.54
    if dens >= 6.0:
        return 16
    if dens >= 3.0:
        return 20
    if dens >= 1.2:
        return 24
    return 28


def _gauss_off(l, m, r):
    if l <= 0.0 or m <= 0.0 or r <= 0.0:
        return 0.0
    ll, lm, lr = np.log(l), np.log(m), np.log(r)
    den = 2.0 * lm - ll - lr
    if den <= 1e-12:
        return 0.0
    return float(np.clip(0.5 * (lr - ll) / den, -0.75, 0.75))


def _subpix(C, ky, kx):
    P = C[ky - 1:ky + 2, kx - 1:kx + 2]
    floor = max(float(P.min()), 0.0) * 0.0
    mn = float(C[ky - 1:ky + 2, kx - 1:kx + 2].min())
    scale = max(float(C[ky, kx]) - mn, 1e-12)
    eps = 1e-6 * scale
    cx = C[ky, kx - 1:kx + 2] - mn + eps
    cy = C[ky - 1:ky + 2, kx] - mn + eps
    fx = _gauss_off(float(cx[0]), float(cx[1]), float(cx[2]))
    fy = _gauss_off(float(cy[0]), float(cy[1]), float(cy[2]))
    return fx, fy


def _design(x, y, order):
    X = x / 20.0
    Y = y / 20.0
    if order == 1:
        return np.column_stack((np.ones_like(X), X, Y))
    return np.column_stack((np.ones_like(X), X, Y, X * X, X * Y, Y * Y))


def _fit_poly(x, y, u, v, ww, order):
    if len(x) < (4 if order == 1 else 7):
        return None
    B = _design(x, y, order)
    base = np.maximum(ww, 1e-12)
    rob = np.ones_like(base)
    bu = bv = None
    for _ in range(5):
        W = base * rob
        BW = B * W[:, None]
        H = B.T @ BW
        tr = max(float(np.trace(H)) / B.shape[1], 1e-12)
        H = H + np.eye(B.shape[1]) * (1e-5 * tr + 1e-10)
        try:
            bu = np.linalg.solve(H, BW.T @ u)
            bv = np.linalg.solve(H, BW.T @ v)
        except np.linalg.LinAlgError:
            return None
        ru = u - B @ bu
        rv = v - B @ bv
        rr = np.sqrt(ru * ru + rv * rv)
        rob = 1.0 / (1.0 + (rr / 2.2) ** 2)
    return bu, bv


def _fallback(PA, PB):
    y, x = np.mgrid[:128, :128]
    w = np.exp(-((x - CX) ** 2 + (y - CY) ** 2) / (2.0 * 35.0 ** 2))
    a = PA * w
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(a)) * np.fft.fft2(PB)).real
    )
    Z = C[64 - 8:64 + 9, 64 - 8:64 + 9]
    j, i = np.unravel_index(np.argmax(Z), Z.shape)
    ky = 64 - 8 + j
    kx = 64 - 8 + i
    mn = float(C[ky - 1:ky + 2, kx - 1:kx + 2].min())
    sc = max(float(C[ky, kx]) - mn, 1e-12)
    eps = 1e-6 * sc
    ax = C[ky, kx - 1:kx + 2] - mn + eps
    ay = C[ky - 1:ky + 2, kx] - mn + eps
    fx = _gauss_off(float(ax[0]), float(ax[1]), float(ax[2]))
    fy = _gauss_off(float(ay[0]), float(ay[1]), float(ay[2]))
    return float(kx - 64 + fx), float(ky - 64 + fy)


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    w = _choose_w(PA)
    half = (w - 1) * 0.5
    wb = w + 2 * R
    if wb > M:
        wb = M

    hh = np.hanning(w)
    hann = np.outer(hh, hh)
    hsum = float(hann.sum()) + 1e-12

    vals = np.arange(-30, 31, 5)
    centers = []
    for dy in vals:
        for dx in vals:
            if dx * dx + dy * dy <= 30.5 * 30.5:
                centers.append((CX + dx, CY + dy))
    P = len(centers)

    Ast = np.zeros((P, M, M), float)
    Bst = np.zeros((P, M, M), float)
    starts = np.zeros((P, 2), int)

    for q, (cx, cy) in enumerate(centers):
        xa = int(round(cx - half))
        ya = int(round(cy - half))
        starts[q] = (ya, xa)
        Ap = PA[ya:ya + w, xa:xa + w].copy()
        Ap = Ap - np.median(Ap)
        Ap = Ap - float((Ap * hann).sum() / hsum)
        Ast[q, :w, :w] = Ap * hann

        yb = ya - R
        xb = xa - R
        if yb < 0 or xb < 0 or yb + wb > 128 or xb + wb > 128:
            continue
        Bst[q, :wb, :wb] = PB[yb:yb + wb, xb:xb + wb]

    FA = np.fft.fft2(Ast, axes=(-2, -1))
    FB = np.fft.fft2(Bst, axes=(-2, -1))
    C = np.fft.ifft2(np.conj(FA) * FB, axes=(-2, -1)).real

    Z = C[:, 1:18, 1:18]
    flat = Z.reshape(P, -1)
    idx = np.argmax(flat, axis=1)
    medc = np.median(flat, axis=1)
    madc = 1.4826 * np.median(np.abs(flat - medc[:, None]), axis=1) + 1e-12

    px, py, pu, pv, pw = [], [], [], [], []

    for q in range(P):
        j = int(idx[q])
        dv_i = j // 17 - 8
        du_i = j % 17 - 8
        ky = R + dv_i
        kx = R + du_i
        peak = float(C[q, ky, kx])
        zsc = (peak - medc[q]) / madc[q]
        if zsc < 4.0:
            continue

        ya, xa = int(starts[q, 0]), int(starts[q, 1])
        y0 = ya + dv_i
        x0 = xa + du_i
        if y0 < 0 or x0 < 0 or y0 + w > 128 or x0 + w > 128:
            continue
        Bwin = PB[y0:y0 + w, x0:x0 + w].copy()
        bm = float((Bwin * hann).sum() / hsum)
        Bc = Bwin - bm
        Aw = Ast[q, :w, :w]
        Bw = Bc * hann
        den = np.sqrt(float((Aw * Aw).sum()) * float((Bw * Bw).sum())) + 1e-12
        ncc = float((Aw * Bw).sum() / den)
        if ncc < 0.10:
            continue

        fx, fy = _subpix(C[q], ky, kx)
        uu = du_i + fx
        vv = dv_i + fy
        qw = float(np.clip(ncc, 0.0, 1.0) * np.clip((zsc - 2.0) / 10.0, 0.1, 1.0))

        px.append(centers[q][0] - CX)
        py.append(centers[q][1] - CY)
        pu.append(uu)
        pv.append(vv)
        pw.append(qw)

    if len(px) < 5:
        return _fallback(PA, PB)

    px = np.asarray(px, float)
    py = np.asarray(py, float)
    pu = np.asarray(pu, float)
    pv = np.asarray(pv, float)
    pw = np.asarray(pw, float)
    rr2 = px * px + py * py

    # Choose a compact but sufficiently supported local model.
    chosen = None
    for sg in (14.0, 18.0, 23.0, 30.0):
        ww = pw * np.exp(-rr2 / (2.0 * sg * sg))
        ww[rr2 > (2.5 * sg) ** 2] = 0.0
        sw = ww.sum()
        sw2 = (ww * ww).sum() + 1e-20
        neff = sw * sw / sw2
        if neff >= 18.0:
            chosen = (sg, 2, ww)
            break
    if chosen is None:
        for sg in (18.0, 23.0, 30.0, 42.0):
            ww = pw * np.exp(-rr2 / (2.0 * sg * sg))
            ww[rr2 > (2.5 * sg) ** 2] = 0.0
            sw = ww.sum()
            sw2 = (ww * ww).sum() + 1e-20
            neff = sw * sw / sw2
            if neff >= 8.0:
                chosen = (sg, 1, ww)
                break
    if chosen is None:
        return _fallback(PA, PB)

    sg, order, ww = chosen
    res = _fit_poly(px, py, pu, pv, ww, order)
    if res is None and order == 2:
        order = 1
        res = _fit_poly(px, py, pu, pv, ww, 1)
    if res is None:
        return _fallback(PA, PB)

    bu, bv = res
    if order == 2:
        veff = 0.033 * w * w
        qc = (8.25 - veff) / (20.0 * 20.0)
        u = float(bu[0] + qc * (bu[3] + bu[5]))
        v = float(bv[0] + qc * (bv[3] + bv[5]))
    else:
        u = float(bu[0])
        v = float(bv[0])

    if not np.isfinite(u) or not np.isfinite(v):
        return _fallback(PA, PB)
    return u, v
