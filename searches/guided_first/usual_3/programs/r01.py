import numpy as np
from scipy import ndimage as nd


def _detect(img, cx, cy, R, nsig=3.0):
    med = np.median(img)
    mad = np.median(np.abs(img - med))
    sig = 1.4826 * mad + 1e-9
    thr = med + nsig * sig
    mx = nd.maximum_filter(img, size=3, mode='nearest')
    mask = (img == mx) & (img > thr)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.empty((0, 2)), np.empty(0)
    keep = (ys > 0) & (ys < img.shape[0] - 1) & (xs > 0) & (xs < img.shape[1] - 1)
    ys, xs = ys[keep], xs[keep]
    if ys.size == 0:
        return np.empty((0, 2)), np.empty(0)
    dd = (xs - cx) ** 2 + (ys - cy) ** 2
    keep = dd <= R * R
    ys, xs = ys[keep], xs[keep]
    if ys.size == 0:
        return np.empty((0, 2)), np.empty(0)

    pos = np.empty((ys.size, 2), float)
    amp = np.empty(ys.size, float)
    for k, (y, x) in enumerate(zip(ys, xs)):
        v = img[y, x]
        denx = img[y, x - 1] - 2.0 * v + img[y, x + 1]
        if denx < -1e-12:
            dx = 0.5 * (img[y, x - 1] - img[y, x + 1]) / denx
            if dx < -0.75 or dx > 0.75:
                dx = float(np.clip(dx, -0.5, 0.5))
        else:
            dx = 0.0
        deny = img[y - 1, x] - 2.0 * v + img[y + 1, x]
        if deny < -1e-12:
            dy = 0.5 * (img[y - 1, x] - img[y + 1, x]) / deny
            if dy < -0.75 or dy > 0.75:
                dy = float(np.clip(dy, -0.5, 0.5))
        else:
            dy = 0.0
        pos[k, 0] = x + dx
        pos[k, 1] = y + dy
        amp[k] = v - med
    return pos, amp


def _corr_init(a, b, cx, cy):
    n = a.shape[0]
    y, x = np.mgrid[:n, :n]
    sigma = 9.0
    w = np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * sigma * sigma)))
    sa = nd.gaussian_filter(a, 0.8)
    sb = nd.gaussian_filter(b, 0.8)
    wa = w * sa

    FA = np.fft.fft2(wa)
    FB = np.fft.fft2(sb)
    C = np.fft.fftshift(np.fft.ifft2(np.conj(FA) * FB).real)

    FW = np.fft.fft2(w)
    FB2 = np.fft.fft2(sb * sb)
    E = np.fft.fftshift(np.fft.ifft2(np.conj(FW) * FB2).real)
    S = C / np.sqrt(np.maximum(E, 1e-12))

    c0 = n // 2
    md = 9
    sub = S[c0 - md:c0 + md + 1, c0 - md:c0 + md + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    j = c0 - md + jj
    i = c0 - md + ii

    def para(l, m, r):
        den = l - 2.0 * m + r
        if den < -1e-12:
            v = 0.5 * (l - r) / den
            if v > 0.5:
                v = 0.5
            elif v < -0.5:
                v = -0.5
            return v
        return 0.0

    du = (i - c0) + para(S[j, i - 1], S[j, i], S[j, i + 1])
    dv = (j - c0) + para(S[j - 1, i], S[j, i], S[j + 1, i])
    return float(du), float(dv)


def _match(pa, pb, aa, ab, pred_disp, r):
    if len(pa) == 0 or len(pb) == 0:
        return []
    if np.ndim(pred_disp) == 1:
        pred = pa + np.asarray(pred_disp)[None, :]
    else:
        pred = pa + pred_disp
    diff = pb[None, :, :] - pred[:, None, :]
    dist = np.sqrt((diff * diff).sum(axis=2))
    ia = np.maximum(aa, 1e-4)[:, None]
    ib = np.maximum(ab, 1e-4)[None, :]
    pen = 0.2 * np.abs(np.log(ib / ia))
    score = dist + pen

    pairs = []
    for i in range(len(pa)):
        idx = np.where(dist[i] <= r)[0]
        for j in idx:
            pairs.append((float(score[i, j]), i, int(j), float(dist[i, j])))
    pairs.sort(key=lambda t: t[0])

    used_a = set()
    used_b = set()
    out = []
    for sc, i, j, dd in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        out.append((i, j, dd))
    return out


def _fit_affine(pa, d, base_w, cx, cy):
    if len(pa) < 2:
        return None
    X = pa[:, 0] - cx
    Y = pa[:, 1] - cy
    A = np.column_stack([np.ones(len(pa)), X, Y])
    W = base_w.copy()
    P = np.zeros((3, 2))
    for _ in range(4):
        w = W
        sw = float(w.sum()) + 1e-12
        H = A.T @ (A * w[:, None])
        H[1, 1] += 0.5 * sw
        H[2, 2] += 0.5 * sw
        H[0, 0] += 1e-9
        Bmat = A.T @ (d * w[:, None])
        try:
            P = np.linalg.solve(H, Bmat)
        except np.linalg.LinAlgError:
            P = np.linalg.lstsq(A, d, rcond=None)[0]
        pred = A @ P
        res = np.sqrt(((d - pred) ** 2).sum(axis=1))
        W = np.maximum(base_w / (1.0 + (res / 0.8) ** 2), 1e-6 * base_w)
    return P


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]
    a = A - G
    b = B - G
    a = a - np.median(a)
    b = b - np.median(b)

    cx = cy = (n - 1) / 2.0
    u0, v0 = _corr_init(a, b, cx, cy)

    sa = nd.gaussian_filter(a, 1.0)
    sb = nd.gaussian_filter(b, 1.0)
    pa, aa = _detect(sa, cx, cy, 16.0, 3.0)
    pb, ab = _detect(sb, cx, cy, 28.0, 3.0)

    if len(pa) >= 3 and len(pb) >= 3:
        sig_fit = 7.0
        m = _match(pa, pb, aa, ab, np.array([u0, v0]), 3.2)
        if len(m) >= 3:
            idx = np.array([t[0] for t in m], int)
            jdx = np.array([t[1] for t in m], int)
            dd = np.array([t[2] for t in m], float)
            pa_m = pa[idx]
            dvec = pb[jdx] - pa[idx]
            r2 = (pa_m[:, 0] - cx) ** 2 + (pa_m[:, 1] - cy) ** 2
            bw = np.exp(-r2 / (2.0 * sig_fit * sig_fit))
            bw *= np.exp(-0.5 * (dd / 0.8) ** 2)
            bw = np.maximum(bw, 1e-4)
            P = _fit_affine(pa_m, dvec, bw, cx, cy)

            if P is not None:
                X = pa[:, 0] - cx
                Y = pa[:, 1] - cy
                pred_disp = np.column_stack([
                    P[0, 0] + P[1, 0] * X + P[2, 0] * Y,
                    P[0, 1] + P[1, 1] * X + P[2, 1] * Y
                ])
                m2 = _match(pa, pb, aa, ab, pred_disp, 2.4)
                if len(m2) >= 3:
                    idx2 = np.array([t[0] for t in m2], int)
                    jdx2 = np.array([t[1] for t in m2], int)
                    dd2 = np.array([t[2] for t in m2], float)
                    pa_m2 = pa[idx2]
                    dvec2 = pb[jdx2] - pa[idx2]
                    r22 = (pa_m2[:, 0] - cx) ** 2 + (pa_m2[:, 1] - cy) ** 2
                    bw2 = np.exp(-r22 / (2.0 * sig_fit * sig_fit))
                    bw2 *= np.exp(-0.5 * (dd2 / 0.8) ** 2)
                    bw2 = np.maximum(bw2, 1e-4)
                    P2 = _fit_affine(pa_m2, dvec2, bw2, cx, cy)
                    if P2 is not None:
                        P = P2

                u = float(P[0, 0])
                v = float(P[0, 1])
                if np.isfinite(u) and np.isfinite(v) and abs(u) < 12.0 and abs(v) < 12.0:
                    return u, v

    return float(u0), float(v0)
