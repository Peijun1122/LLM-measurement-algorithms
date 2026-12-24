import numpy as np
from scipy import ndimage as nd

CX = CY = 63.5
Y, X = np.mgrid[0:128, 0:128].astype(float)


def _prep(I, G):
    d = np.asarray(I, float) - np.asarray(G, float)
    d = d - nd.gaussian_filter(d, 4.0, mode='nearest')
    return nd.gaussian_filter(d, 0.45, mode='nearest')


def _gauss_off(l, m, r):
    if l <= 0.0 or m <= 0.0 or r <= 0.0:
        return 0.0
    ll, lm, lr = np.log(l), np.log(m), np.log(r)
    den = 2.0 * lm - ll - lr
    if den >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (lr - ll) / den, -0.75, 0.75))


def _sub3(C, ky, kx):
    ax = C[ky, kx - 1:kx + 2]
    ay = C[ky - 1:ky + 2, kx]
    out = []
    for a in (ax, ay):
        mn = float(a.min())
        sc = max(float(a.max()) - mn, 1e-12)
        eps = 1e-6 * sc + 1e-12
        v = np.maximum(a - mn, 0.0) + eps
        l = np.log(v)
        d = l[0] - 2.0 * l[1] + l[2]
        if d >= -1e-12:
            out.append(0.0)
        else:
            out.append(float(np.clip(0.5 * (l[0] - l[2]) / d, -0.75, 0.75)))
    return out[0], out[1]


def _fallback(PA, PB):
    w = np.exp(-((X - CX) ** 2 + (Y - CY) ** 2) / (2.0 * 28.0 ** 2))
    a = PA * w
    C = np.fft.fftshift(np.fft.ifft2(
        np.conj(np.fft.fft2(a)) * np.fft.fft2(PB)
    ).real)
    R = 8
    Z = C[64 - R:64 + R + 1, 64 - R:64 + R + 1]
    j, i = np.unravel_index(np.argmax(Z), Z.shape)
    ky, kx = 64 - R + int(j), 64 - R + int(i)
    fx, fy = _sub3(C, ky, kx)
    return (float(np.clip(kx - 64 + fx, -9.0, 9.0)),
            float(np.clip(ky - 64 + fy, -9.0, 9.0)))


def _initial_field(PA, PB, sig, med):
    # density estimate sets local correlation window size
    mx = nd.maximum_filter(PA, size=3, mode='nearest')
    cnt = int(np.sum((PA == mx) & (PA > med + 2.7 * sig)))
    dens = 100.0 * cnt / (128.0 * 128.0)
    if dens >= 7.0:
        w = 17
    elif dens >= 3.5:
        w = 19
    elif dens >= 1.6:
        w = 23
    else:
        w = 29

    half = w // 2
    R = 9
    wb = w + 2 * R
    M = 64
    offs = (np.arange(9) - 4) * 9
    n = 81
    Ast = np.zeros((n, M, M), float)
    Bst = np.zeros((n, M, M), float)
    hh = np.hanning(w)
    hann = np.outer(hh, hh)
    hsum = float(hann.sum()) + 1e-12

    starts = np.zeros((n, 2), int)
    q = 0
    for dy in offs:
        for dx in offs:
            cx = 64 + int(dx)
            cy = 64 + int(dy)
            xa = cx - half
            ya = cy - half
            starts[q] = (ya, xa)
            Ap = PA[ya:ya + w, xa:xa + w].copy()
            Ap -= Ap.mean()
            Ap -= float((Ap * hann).sum() / hsum)
            Ast[q, :w, :w] = Ap * hann
            Bst[q, :wb, :wb] = PB[ya - R:ya - R + wb,
                                   xa - R:xa - R + wb]
            q += 1

    FA = np.fft.rfft2(Ast, axes=(-2, -1))
    FB = np.fft.rfft2(Bst, axes=(-2, -1))
    C = np.fft.irfft2(np.conj(FA) * FB, s=(M, M), axes=(-2, -1))

    Z = C[:, R - 8:R + 9, R - 8:R + 9]
    flat = Z.reshape(n, -1)
    idx = np.argmax(flat, axis=1)
    medc = np.median(flat, axis=1)
    madc = 1.4826 * np.median(np.abs(flat - medc[:, None]), axis=1) + 1e-12

    GU = np.zeros((9, 9), float)
    GV = np.zeros((9, 9), float)
    GW = np.zeros((9, 9), float)

    q = 0
    for iy, dy in enumerate(offs):
        for ix, dx in enumerate(offs):
            j = int(idx[q])
            row = j // 17
            col = j % 17
            dv_i = row - 8
            du_i = col - 8
            ky = R + dv_i
            kx = R + du_i
            peak = float(C[q, ky, kx])
            zsc = (peak - medc[q]) / madc[q]

            ya, xa = int(starts[q, 0]), int(starts[q, 1])
            Bw0 = PB[ya + dv_i:ya + dv_i + w,
                     xa + du_i:xa + du_i + w]
            if Bw0.shape != (w, w):
                q += 1
                continue
            Bc = Bw0 - Bw0.mean()
            Bc = Bc - float((Bc * hann).sum() / hsum)
            Bcw = Bc * hann
            Aw = Ast[q, :w, :w]
            den = np.sqrt(float((Aw * Aw).sum()) *
                          float((Bcw * Bcw).sum())) + 1e-12
            ncc = float((Aw * Bcw).sum() / den)

            if zsc > 2.8 and ncc > 0.10:
                fx, fy = _sub3(C[q], ky, kx)
                uu = float(du_i + fx)
                vv = float(dv_i + fy)
                wt = np.clip(ncc, 0.0, 1.0) * np.clip(
                    (zsc - 2.0) / 8.0, 0.12, 1.5
                )
                if np.isfinite(uu + vv) and abs(uu) < 9.0 and abs(vv) < 9.0:
                    GU[iy, ix] = uu
                    GV[iy, ix] = vv
                    GW[iy, ix] = max(wt, 0.04)
            q += 1

    # suppress isolated wrong peaks while retaining sharp shear
    GW2 = GW.copy()
    for iy in range(9):
        for ix in range(9):
            if GW[iy, ix] <= 0.0:
                continue
            uu, vv = [], []
            for jy in range(max(0, iy - 1), min(9, iy + 2)):
                for jx in range(max(0, ix - 1), min(9, ix + 2)):
                    if (jy != iy or jx != ix) and GW[jy, jx] > 0.0:
                        uu.append(GU[jy, jx])
                        vv.append(GV[jy, jx])
            if len(uu) >= 4:
                mu, mv = float(np.median(uu)), float(np.median(vv))
                if (GU[iy, ix] - mu) ** 2 + (GV[iy, ix] - mv) ** 2 > 3.5 ** 2:
                    GW2[iy, ix] *= 0.05
    GW = GW2

    valid = GW > 1e-5
    if int(valid.sum()) < 5:
        return None

    GU0 = np.where(valid, GU, 0.0)
    GV0 = np.where(valid, GV, 0.0)
    inds = nd.distance_transform_edt(~valid, return_distances=False,
                                     return_indices=True)
    GUf = GU0[inds[0], inds[1]]
    GVf = GV0[inds[0], inds[1]]
    GUf = nd.gaussian_filter(GUf, 0.45, mode='nearest')
    GVf = nd.gaussian_filter(GVf, 0.45, mode='nearest')

    gyc = (Y - 64.0) / 9.0 + 4.0
    gxc = (X - 64.0) / 9.0 + 4.0
    U = nd.map_coordinates(GUf, [gyc, gxc], order=1, mode='nearest')
    V = nd.map_coordinates(GVf, [gyc, gxc], order=1, mode='nearest')
    return U, V


def estimate(A, B, G):
    PA = _prep(A, G)
    PB = _prep(B, G)

    med = float(np.median(PA))
    sig = 1.4826 * float(np.median(np.abs(PA - med))) + 1e-9
    sig = max(sig, 1e-6)

    init = _initial_field(PA, PB, sig, med)
    if init is None:
        return _fallback(PA, PB)
    U, V = init

    # Dense robust Lucas-Kanade residuals, coarse to fine support.
    lam = 0.85 * sig * sig
    for sw in (4.0, 3.0, 2.3, 1.9, 1.7):
        xx = X + U
        yy = Y + V
        valid = (xx >= 0.0) & (xx <= 127.0) & (yy >= 0.0) & (yy <= 127.0)
        BW = nd.map_coordinates(PB, [yy, xx], order=3, mode='nearest')
        gy, gx = np.gradient(BW)
        r = BW - PA

        wa = np.clip((PA - 1.0 * sig) / (2.0 * sig), 0.0, 1.0)
        wb = np.clip((BW - 1.0 * sig) / (2.0 * sig), 0.0, 1.0)
        sup = np.maximum(wa, wb)
        sup = np.where(valid, sup, 0.0)

        sel = sup > 0.15
        if int(sel.sum()) >= 40:
            ar = np.abs(r[sel])
            q60 = float(np.percentile(ar, 60))
            srob = max(2.5 * sig, 1.8 * q60)
        else:
            srob = 3.0 * sig

        rho = 1.0 / (1.0 + (r / srob) ** 2)
        wt = sup * rho

        gxx = nd.gaussian_filter(wt * gx * gx, sw, mode='constant')
        gxy = nd.gaussian_filter(wt * gx * gy, sw, mode='constant')
        gyy = nd.gaussian_filter(wt * gy * gy, sw, mode='constant')
        bx = nd.gaussian_filter(wt * gx * r, sw, mode='constant')
        by = nd.gaussian_filter(wt * gy * r, sw, mode='constant')

        gxx = gxx + lam
        gyy = gyy + lam
        det = gxx * gyy - gxy * gxy
        det = np.maximum(det, 1e-18)

        du = (gxy * by - gyy * bx) / det
        dv = (gxy * bx - gxx * by) / det
        du = np.clip(du, -0.8, 0.8)
        dv = np.clip(dv, -0.8, 0.8)

        U = np.clip(U + du, -9.0, 9.0)
        V = np.clip(V + dv, -9.0, 9.0)

    U = nd.gaussian_filter(U, 0.6, mode='nearest')
    V = nd.gaussian_filter(V, 0.6, mode='nearest')

    u = float(U[59:69, 59:69].mean())
    v = float(V[59:69, 59:69].mean())
    if not (np.isfinite(u) and np.isfinite(v)):
        return _fallback(PA, PB)
    return float(np.clip(u, -9.0, 9.0)), float(np.clip(v, -9.0, 9.0))
