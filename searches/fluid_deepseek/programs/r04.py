import numpy as np
from scipy import ndimage as nd

FULL = 128
C0 = 63.5
SEARCH = 18
CROP0, CN = 32, 64
CC = 31.5


def _p3(l, m, r):
    d = l - 2.0 * m + r
    if d >= 0.0:
        return 0.0
    return float(np.clip(0.5 * (l - r) / d, -0.5, 0.5))


def _prep_pair(A, B, G):
    da = np.asarray(A, float) - np.asarray(G, float)
    db = np.asarray(B, float) - np.asarray(G, float)
    da = da - nd.gaussian_filter(da, 5.0)
    db = db - nd.gaussian_filter(db, 5.0)
    both = np.concatenate([da.ravel()[::4], db.ravel()[::4]])
    med = float(np.median(both))
    mad = 1.4826 * float(np.median(np.abs(both - med))) + 1e-9
    sc = max(3.5 * mad, 1e-6)
    za = np.arcsinh(np.clip(da - med, 0.0, None) / sc)
    zb = np.arcsinh(np.clip(db - med, 0.0, None) / sc)
    return za, zb


# central 24x24 material support in the 64x64 working crop
YYc, XXc = np.mgrid[:CN, :CN].astype(float)
_dx = XXc - CC
_dy = YYc - CC
_sel = (np.abs(_dx) <= 11.8) & (np.abs(_dy) <= 11.8)
_ys = YYc[_sel]
_xs = XXc[_sel]
_xn = _dx[_sel] / 12.0
_yn = _dy[_sel] / 12.0
_w0 = np.exp(-(_dx[_sel] ** 2 + _dy[_sel] ** 2) / (2.0 * 6.5 ** 2))
_sw = float(_w0.sum()) + 1e-12


def _candidates(za, zb):
    Y, X = np.mgrid[:FULL, :FULL].astype(float)
    dx = X - C0
    dy = Y - C0
    wcen = np.exp(-(dx * dx + dy * dy) / (2.0 * 8.0 ** 2))
    wcen *= (np.abs(dx) <= 12.2) & (np.abs(dy) <= 12.2)
    a = za * wcen
    c = np.fft.fftshift(
        np.fft.irfft2(np.conj(np.fft.rfft2(a)) * np.fft.rfft2(zb), s=(FULL, FULL))
    ).real
    cen = FULL // 2
    S = c[cen - SEARCH:cen + SEARCH + 1, cen - SEARCH:cen + SEARCH + 1]
    mx = nd.maximum_filter(S, size=3)
    smax = float(S.max())
    out = []
    if smax > 0.0:
        pk = (S == mx) & (S > 0.20 * smax)
        pk[[0, -1], :] = False
        pk[:, [0, -1]] = False
        ii, jj = np.nonzero(pk)
        if len(ii):
            order = np.argsort(-S[ii, jj])[:5]
            for k in order:
                i = int(ii[k])
                j = int(jj[k])
                u = (j - SEARCH) + _p3(S[i, j - 1], S[i, j], S[i, j + 1])
                v = (i - SEARCH) + _p3(S[i - 1, j], S[i, j], S[i + 1, j])
                out.append((float(u), float(v)))
    if len(out) == 0:
        i, j = np.unravel_index(np.argmax(S), S.shape)
        out.append((float(j - SEARCH), float(i - SEARCH)))
    if all(np.hypot(u, v) > 1.0 for u, v in out):
        out.append((0.0, 0.0))
    return out[:6]


def _make_scales(za, zb):
    A = za[CROP0:CROP0 + CN, CROP0:CROP0 + CN]
    B = zb[CROP0:CROP0 + CN, CROP0:CROP0 + CN]
    data = []
    for sg, its in ((1.4, 8), (0.65, 6), (0.0, 5)):
        if sg > 0.0:
            a = nd.gaussian_filter(A, sg)
            b = nd.gaussian_filter(B, sg)
        else:
            a = A
            b = B
        cb = nd.spline_filter(b, 3, mode='nearest')
        gy, gx = np.gradient(a)
        data.append((a[_sel], gx[_sel], gy[_sel], cb, its))
    return data


def _fit(start, scales):
    p = np.array([start[0], 0.0, 0.0, start[1], 0.0, 0.0], float)
    for a_s, gxa, gya, cb, its in scales:
        for _ in range(its):
            U = p[0] + p[1] * _xn + p[2] * _yn
            V = p[3] + p[4] * _xn + p[5] * _yn
            yb = _ys + V
            xb = _xs + U
            inside = (yb >= 0.0) & (yb <= CN - 1.0) & (xb >= 0.0) & (xb <= CN - 1.0)
            bw = nd.map_coordinates(cb, [yb, xb], order=3, mode='nearest', prefilter=False)
            r = bw - a_s

            rms = float(np.sqrt(np.mean(r * r))) + 1e-8
            mad = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-8
            sc = max(mad, 0.20 * rms, 0.03)
            w = _w0 * inside / (1.0 + (r / (2.4 * sc)) ** 2)

            J = np.stack([gxa, gxa * _xn, gxa * _yn,
                          gya, gya * _xn, gya * _yn], axis=1)
            H = J.T @ (J * w[:, None])
            tr = float(np.trace(H))
            H += np.eye(6) * (1.0e-3 * tr + 1.0e-9)
            rhs = J.T @ (w * r)
            try:
                dp = -np.linalg.solve(H, rhs)
            except np.linalg.LinAlgError:
                break

            dp[0] = np.clip(dp[0], -1.0, 1.0)
            dp[3] = np.clip(dp[3], -1.0, 1.0)
            dp[[1, 2, 4, 5]] = np.clip(dp[[1, 2, 4, 5]], -0.5, 0.5)
            p = p + dp
            if abs(dp[0]) + abs(dp[3]) + 0.3 * np.abs(dp[[1, 2, 4, 5]]).sum() < 1.0e-3:
                break
    return p


def _score(p, scales):
    a_s, _, _, cb, _ = scales[-1]
    U = p[0] + p[1] * _xn + p[2] * _yn
    V = p[3] + p[4] * _xn + p[5] * _yn
    bw = nd.map_coordinates(cb, [_ys + V, _xs + U], order=3,
                            mode='nearest', prefilter=False)
    r = bw - a_s
    sc = np.sqrt(float((_w0 * a_s * a_s).sum()) / _sw) + 1e-6
    return float((_w0 * np.log1p((r / (2.0 * sc)) ** 2)).sum() / _sw)


def estimate(A, B, G):
    za, zb = _prep_pair(A, B, G)
    starts = _candidates(za, zb)
    scales = _make_scales(za, zb)

    best = None
    for st in starts:
        p = _fit(st, scales)
        e = _score(p, scales)
        if best is None or e < best[0] - 1e-9:
            best = (e, p)

    p = best[1]
    return float(p[0]), float(p[3])
