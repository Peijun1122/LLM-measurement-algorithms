import numpy as np
from scipy import ndimage as nd


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= -1e-12:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _init_shift(a, b, sigma=14.0, R=11):
    n = a.shape[0]
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[:n, :n].astype(float)
    win = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * sigma * sigma))
    aa = (a - a.mean()) * win
    bb = (b - b.mean()) * win
    C = np.fft.fftshift(
        np.fft.ifft2(np.conj(np.fft.fft2(aa)) * np.fft.fft2(bb)).real
    )
    c0 = n // 2
    S = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    j, i = np.unravel_index(np.argmax(S), S.shape)
    j = int(np.clip(j, 1, 2 * R - 1))
    i = int(np.clip(i, 1, 2 * R - 1))
    u = (i - R) + _p3(S[j, i - 1], S[j, i], S[j, i + 1])
    v = (j - R) + _p3(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(u), float(v)


def _down2(f):
    f = nd.gaussian_filter(f, 0.8, mode='nearest')
    return f[::2, ::2]


def _upsample(f, shape):
    sy = shape[0] / float(f.shape[0])
    sx = shape[1] / float(f.shape[1])
    out = nd.zoom(f, (sy, sx), order=1, mode='nearest', prefilter=False)
    if out.shape != shape:
        z = np.zeros(shape, dtype=float)
        h = min(shape[0], out.shape[0])
        w = min(shape[1], out.shape[1])
        z[:h, :w] = out[:h, :w]
        out = z
    return out


def _dense_level(a, b, u, v, sigma_s, iters, order, sym_after=None):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)
    u = u.copy()
    v = v.copy()

    if order == 3:
        acoef = nd.spline_filter(a, order=3, mode='nearest')
        bcoef = nd.spline_filter(b, order=3, mode='nearest')
    else:
        acoef = a
        bcoef = b

    gya0, gxa0 = np.gradient(a)

    for it in range(iters):
        symmetric = sym_after is not None and it >= sym_after

        if order == 3:
            if symmetric:
                aw = nd.map_coordinates(
                    acoef, [Y - 0.5 * v, X - 0.5 * u],
                    order=3, mode='nearest', prefilter=False
                )
                bw = nd.map_coordinates(
                    bcoef, [Y + 0.5 * v, X + 0.5 * u],
                    order=3, mode='nearest', prefilter=False
                )
            else:
                bw = nd.map_coordinates(
                    bcoef, [Y + v, X + u],
                    order=3, mode='nearest', prefilter=False
                )
        else:
            if symmetric:
                aw = nd.map_coordinates(
                    acoef, [Y - 0.5 * v, X - 0.5 * u],
                    order=1, mode='nearest'
                )
                bw = nd.map_coordinates(
                    bcoef, [Y + 0.5 * v, X + 0.5 * u],
                    order=1, mode='nearest'
                )
            else:
                bw = nd.map_coordinates(
                    bcoef, [Y + v, X + u],
                    order=1, mode='nearest'
                )

        if symmetric:
            gya, gxa = np.gradient(aw)
            r = bw - aw
        else:
            gya, gxa = gya0, gxa0
            r = bw - a

        med = float(np.median(r))
        rr = r - med
        sc = 1.4826 * float(np.median(np.abs(rr))) + 1e-4
        rw = 1.0 / (1.0 + (rr / (2.2 * sc)) ** 2)

        gyb, gxb = np.gradient(bw)
        gx = 0.5 * (gxa + gxb)
        gy = 0.5 * (gya + gyb)

        wgx2 = nd.gaussian_filter(rw * gx * gx, sigma_s, mode='nearest')
        wgy2 = nd.gaussian_filter(rw * gy * gy, sigma_s, mode='nearest')
        wgxy = nd.gaussian_filter(rw * gx * gy, sigma_s, mode='nearest')
        bx = nd.gaussian_filter(rw * gx * rr, sigma_s, mode='nearest')
        by = nd.gaussian_filter(rw * gy * rr, sigma_s, mode='nearest')

        tr = wgx2 + wgy2
        mtr = float(np.median(tr)) + 1e-9
        ratio = np.clip(tr / mtr, 0.0, 6.0)

        medx = float(np.median(wgx2)) + 1e-5
        medy = float(np.median(wgy2)) + 1e-5
        reg = 1e-3 * mtr
        lam = 0.040
        A11 = wgx2 + reg + lam * medx
        A22 = wgy2 + reg + lam * medy
        A12 = wgxy
        det = A11 * A22 - A12 * A12 + 1e-12

        du0 = -(A22 * bx - A12 * by) / det
        dv0 = -(-A12 * bx + A11 * by) / det

        lim = 1.0 if n > 32 else 0.75
        du0 = np.clip(du0, -lim, lim)
        dv0 = np.clip(dv0, -lim, lim)

        du_s = nd.gaussian_filter(du0, 0.85, mode='nearest')
        dv_s = nd.gaussian_filter(dv0, 0.85, mode='nearest')
        beta = np.clip(1.15 / (1.0 + 0.70 * ratio), 0.12, 0.90)
        du = (1.0 - beta) * du0 + beta * du_s
        dv = (1.0 - beta) * dv0 + beta * dv_s

        u += du
        v += dv

        alpha = np.clip(0.06 + 0.10 / (1.0 + ratio), 0.06, 0.16)
        u = (1.0 - alpha) * u + alpha * nd.gaussian_filter(
            u, 1.2, mode='nearest'
        )
        v = (1.0 - alpha) * v + alpha * nd.gaussian_filter(
            v, 1.2, mode='nearest'
        )

        u = np.clip(u, -11.0, 11.0)
        v = np.clip(v, -11.0, 11.0)

        if max(float(np.max(np.abs(du))),
               float(np.max(np.abs(dv)))) < 1e-3:
            break

    return u, v


def _residual_quadratic_center(a, b, u, v, field_rms):
    n = a.shape[0]
    Y, X = np.mgrid[:n, :n].astype(float)

    roughness = float(np.exp(-(field_rms / 0.14) ** 2))
    use_symmetric = roughness > 0.52

    bcoef = nd.spline_filter(b, order=3, mode='nearest')
    if use_symmetric:
        acoef = nd.spline_filter(a, order=3, mode='nearest')
        aw = nd.map_coordinates(
            acoef, [Y - 0.5 * v, X - 0.5 * u],
            order=3, mode='nearest', prefilter=False
        )
        bw = nd.map_coordinates(
            bcoef, [Y + 0.5 * v, X + 0.5 * u],
            order=3, mode='nearest', prefilter=False
        )
        r = bw - aw
        gya, gxa = np.gradient(aw)
        gyb, gxb = np.gradient(bw)
    else:
        bw = nd.map_coordinates(
            bcoef, [Y + v, X + u],
            order=3, mode='nearest', prefilter=False
        )
        r = bw - a
        gya, gxa = np.gradient(a)
        gyb, gxb = np.gradient(bw)

    med = float(np.median(r))
    rr = r - med
    sc = 1.4826 * float(np.median(np.abs(rr))) + 1e-4
    rw = 1.0 / (1.0 + (rr / (2.5 * sc)) ** 2)

    gx = 0.5 * (gxa + gxb)
    gy = 0.5 * (gya + gyb)

    energy = rw * (gx * gx + gy * gy)
    ref_energy = float(np.median(energy)) + 1e-9

    center = (n - 1) / 2.0
    off = np.sqrt(8.25 * 3.0) * 0.7745966692414834
    nodes = np.array([center - off, center, center + off])
    w1 = np.array([5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0])
    w2 = w1[:, None] * w1[None, :]

    ext = 17
    U_nodes = np.zeros((3, 3), dtype=float)
    V_nodes = np.zeros((3, 3), dtype=float)

    ridge_base = np.array(
        [1e-5, 3e-4, 3e-4, 1.5e-3, 3e-3, 1.5e-3], dtype=float
    )
    ridge = np.concatenate([ridge_base, ridge_base])

    for jy in range(3):
        yc = nodes[jy]
        y0 = max(0, int(np.floor(yc - ext)))
        y1 = min(n, int(np.ceil(yc + ext)) + 1)
        for ix in range(3):
            xc = nodes[ix]
            x0 = max(0, int(np.floor(xc - ext)))
            x1 = min(n, int(np.ceil(xc + ext)) + 1)

            Yp, Xp = np.mgrid[y0:y1, x0:x1].astype(float)
            dx = Xp - xc
            dy = Yp - yc

            local_e = float(np.mean(energy[y0:y1, x0:x1])) / ref_energy
            bright = float(np.clip((local_e - 1.02) / 0.38, 0.0, 1.0))
            dark = float(np.clip((0.68 - local_e) / 0.22, 0.0, 1.0))
            sig_q = 6.0 - 0.60 * bright * roughness + 0.30 * dark

            gw = np.exp(-(dx * dx + dy * dy) / (2.0 * sig_q * sig_q))

            gxp = gx[y0:y1, x0:x1]
            gyp = gy[y0:y1, x0:x1]
            rrp = rr[y0:y1, x0:x1]
            w = (gw * rw[y0:y1, x0:x1]).ravel()

            xn = (dx / sig_q).ravel()
            yn = (dy / sig_q).ravel()
            Bf = np.stack(
                [np.ones_like(xn), xn, yn,
                 xn * xn, xn * yn, yn * yn], axis=1
            )
            J = np.empty((xn.size, 12), dtype=float)
            J[:, :6] = gxp.ravel()[:, None] * Bf
            J[:, 6:] = gyp.ravel()[:, None] * Bf

            H = J.T @ (J * w[:, None])
            rhs = J.T @ (w * rrp.ravel())
            trh = float(np.trace(H)) / 12.0 + 1e-12
            H[np.arange(12), np.arange(12)] += (
                ridge * trh + 1e-12 * trh + 1e-15
            )

            try:
                dp = np.linalg.solve(H, -rhs)
            except np.linalg.LinAlgError:
                continue

            du_n = float(np.clip(dp[0], -0.7, 0.7))
            dv_n = float(np.clip(dp[6], -0.7, 0.7))
            if np.isfinite(du_n) and np.isfinite(dv_n):
                U_nodes[jy, ix] = du_n
                V_nodes[jy, ix] = dv_n

    du_c = float(np.clip((U_nodes * w2).sum(), -0.7, 0.7))
    dv_c = float(np.clip((V_nodes * w2).sum(), -0.7, 0.7))
    return du_c, dv_c


def _fit_quad(F, B, base_w):
    Fv = F.ravel()
    w = base_w.ravel().copy()
    coef = np.zeros(6, dtype=float)
    for _ in range(3):
        H = B.T @ (B * w[:, None])
        H[np.arange(6), np.arange(6)] += 1e-7 * (
            float(np.trace(H)) / 6.0 + 1e-12
        )
        rhs = B.T @ (w * Fv)
        try:
            coef = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            return np.zeros(6, dtype=float), False
        res = Fv - B @ coef
        med = float(np.median(res))
        sc = 1.4826 * float(np.median(np.abs(res - med))) + 0.02
        w = base_w.ravel() / (
            1.0 + ((res - med) / (2.5 * sc)) ** 2
        )
    return coef, True


def _fit_cubic(F, B, base_w):
    Fv = F.ravel()
    w = base_w.ravel().copy()
    coef = np.zeros(10, dtype=float)
    ridge = np.array(
        [1e-7, 4e-6, 4e-6, 2e-6, 2e-6, 2e-6,
         5e-5, 5e-5, 5e-5, 5e-5], dtype=float
    )
    for _ in range(4):
        H = B.T @ (B * w[:, None])
        trh = float(np.trace(H)) / 10.0 + 1e-12
        H[np.arange(10), np.arange(10)] += ridge * trh + 1e-18
        rhs = B.T @ (w * Fv)
        try:
            coef = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            return np.zeros(10, dtype=float), False
        res = Fv - B @ coef
        med = float(np.median(res))
        sc = 1.4826 * float(np.median(np.abs(res - med))) + 0.02
        w = base_w.ravel() / (
            1.0 + ((res - med) / (2.5 * sc)) ** 2
        )
    return coef, True


def _poly3(dx, dy):
    x = dx / 12.0
    y = dy / 12.0
    x2 = x * x
    y2 = y * y
    return np.stack(
        [np.ones_like(x), x, y, x2, x * y, y2,
         x2 * x, x2 * y, x * y2, y2 * y], axis=1
    )


def _local_field_mean(u, v, u_mean, v_mean):
    n = u.shape[0]
    c = (n - 1) / 2.0
    Y, X = np.mgrid[:n, :n].astype(float)
    dx = X - c
    dy = Y - c
    r2 = dx * dx + dy * dy

    mask = r2 <= 16.0 * 16.0
    xs = (dx / 12.0)[mask]
    ys = (dy / 12.0)[mask]
    B = np.stack(
        [np.ones_like(xs), xs, ys,
         xs * xs, xs * ys, ys * ys], axis=1
    )
    gw = np.exp(-r2[mask] / (2.0 * 12.0 * 12.0))

    cu, ok1 = _fit_quad(u[mask], B, gw)
    cv, ok2 = _fit_quad(v[mask], B, gw)
    if not (ok1 and ok2):
        return u_mean, v_mean, 0.0

    mean_x2 = 8.25 / 144.0
    uq = float(cu[0] + (cu[3] + cu[5]) * mean_x2)
    vq = float(cv[0] + (cv[3] + cv[5]) * mean_x2)
    if not (np.isfinite(uq) and np.isfinite(vq)):
        return u_mean, v_mean, 0.0

    m2 = r2 <= 10.0 * 10.0
    xs2 = (dx / 12.0)[m2]
    ys2 = (dy / 12.0)[m2]
    B2 = np.stack(
        [np.ones_like(xs2), xs2, ys2,
         xs2 * xs2, xs2 * ys2, ys2 * ys2], axis=1
    )
    wr = np.exp(-r2[m2] / (2.0 * 8.0 * 8.0))
    ru = u[m2] - B2 @ cu
    rv = v[m2] - B2 @ cv
    rmsu = float(np.sqrt(np.sum(wr * ru * ru) / (np.sum(wr) + 1e-12)))
    rmsv = float(np.sqrt(np.sum(wr * rv * rv) / (np.sum(wr) + 1e-12)))
    rms_q = float(np.sqrt(0.5 * (rmsu * rmsu + rmsv * rmsv)))

    rms = rms_q
    cap = 0.78
    if rms_q > 0.085:
        dxm = dx[mask]
        dym = dy[mask]
        Bc = _poly3(dxm, dym)
        ccu, okc1 = _fit_cubic(u[mask], Bc, gw)
        ccv, okc2 = _fit_cubic(v[mask], Bc, gw)
        if okc1 and okc2:
            uqc = float(ccu[0] + (ccu[3] + ccu[5]) * mean_x2)
            vqc = float(ccv[0] + (ccv[3] + ccv[5]) * mean_x2)
            Bc2 = _poly3(dx[m2], dy[m2])
            ruc = u[m2] - Bc2 @ ccu
            rvc = v[m2] - Bc2 @ ccv
            rmsuc = float(np.sqrt(
                np.sum(wr * ruc * ruc) / (np.sum(wr) + 1e-12)
            ))
            rmsvc = float(np.sqrt(
                np.sum(wr * rvc * rvc) / (np.sum(wr) + 1e-12)
            ))
            rms_c = float(np.sqrt(0.5 * (rmsuc * rmsuc + rmsvc * rmsvc)))
            if np.isfinite(uqc) and np.isfinite(vqc) and np.isfinite(rms_c):
                uq, vq = uqc, vqc
                rms = rms_c
                cap = 0.80

    blend = cap * float(np.exp(-(rms / 0.115) ** 2))
    delta = float(np.hypot(uq - u_mean, vq - v_mean))
    blend *= float(np.exp(-(delta / 0.32) ** 2))
    blend = min(max(blend, 0.0), cap)

    return (
        (1.0 - blend) * u_mean + blend * uq,
        (1.0 - blend) * v_mean + blend * vq,
        rms_q,
    )


def estimate(A, B, G):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    G = np.asarray(G, dtype=float)

    a_full = A - G
    b_full = B - G
    med = 0.5 * (float(np.median(a_full)) + float(np.median(b_full)))
    a_full -= med
    b_full -= med

    q = np.concatenate([a_full.ravel(), b_full.ravel()])
    sc = 1.4826 * float(np.median(np.abs(q - np.median(q)))) + 1e-9
    a_full /= sc
    b_full /= sc

    k0 = (a_full.shape[0] - 64) // 2
    ac0 = a_full[k0:k0 + 64, k0:k0 + 64]
    bc0 = b_full[k0:k0 + 64, k0:k0 + 64]
    u0, v0 = _init_shift(
        nd.gaussian_filter(ac0, 0.9, mode='nearest'),
        nd.gaussian_filter(bc0, 0.9, mode='nearest'),
        sigma=14.0, R=11
    )

    a1 = _down2(a_full)
    b1 = _down2(b_full)
    a2 = _down2(a1)
    b2 = _down2(b1)

    u = np.full(a2.shape, u0 / 4.0, dtype=float)
    v = np.full(a2.shape, v0 / 4.0, dtype=float)

    u, v = _dense_level(a2, b2, u, v, 2.3, 5, 1)

    u = _upsample(u, a1.shape) * 2.0
    v = _upsample(v, a1.shape) * 2.0
    u, v = _dense_level(a1, b1, u, v, 2.6, 4, 1)

    u1c = u[16:48, 16:48]
    v1c = v[16:48, 16:48]
    uc = _upsample(u1c, (64, 64)) * 2.0
    vc = _upsample(v1c, (64, 64)) * 2.0

    a = a_full[32:96, 32:96].copy()
    b = b_full[32:96, 32:96].copy()

    u, v = _dense_level(a, b, uc, vc, 3.0, 5, 3, sym_after=0)

    u_base = float(u[27:37, 27:37].mean())
    v_base = float(v[27:37, 27:37].mean())

    u_mean, v_mean, field_rms = _local_field_mean(u, v, u_base, v_base)
    du_c, dv_c = _residual_quadratic_center(a, b, u, v, field_rms)

    u_c = float(np.clip(u_mean + du_c, -11.0, 11.0))
    v_c = float(np.clip(v_mean + dv_c, -11.0, 11.0))
    return u_c, v_c
