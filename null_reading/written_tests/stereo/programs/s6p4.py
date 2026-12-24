import numpy as np


def _integrate(a):
    H, W = a.shape
    I = np.zeros((H + 1, W + 1), dtype=np.float64)
    I[1:, 1:] = np.cumsum(np.cumsum(a, axis=0), axis=1)
    return I


def _make_box(r, H, W):
    ys = np.arange(H)
    xs = np.arange(W)
    y0 = np.clip(ys - r, 0, H)
    y1 = np.clip(ys + r + 1, 0, H)
    x0 = np.clip(xs - r, 0, W)
    x1 = np.clip(xs + r + 1, 0, W)
    cnt = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    return (y0, y1, x0, x1, cnt.astype(np.float64))


def _bsum(I, box):
    y0, y1, x0, x1, cnt = box
    S = (I[y1[:, None], x1[None, :]] - I[y0[:, None], x1[None, :]]
         - I[y1[:, None], x0[None, :]] + I[y0[:, None], x0[None, :]])
    return S, cnt


def estimate(L, R):
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    H, W = L.shape
    D = 61

    b3 = _make_box(3, H, W)
    b5 = _make_box(5, H, W)

    IL = _integrate(L)
    IL2 = _integrate(L * L)

    # Precompute left statistics for both window sizes.
    sL3, cnt3 = _bsum(IL, b3)
    sL23, _ = _bsum(IL2, b3)
    vL3 = np.maximum(sL23 - sL3 * sL3 / cnt3, 0.0)

    sL5, cnt5 = _bsum(IL, b5)
    sL25, _ = _bsum(IL2, b5)
    vL5 = np.maximum(sL25 - sL5 * sL5 / cnt5, 0.0)

    stdL = np.sqrt(vL3 / cnt3)
    tw = np.clip(stdL / 6.0, 0.0, 1.0)

    C = np.zeros((D, H, W), dtype=np.float32)

    for d in range(D):
        s = 64 - d
        A = R[:, s:s + W]

        IR = _integrate(A)
        IR2 = _integrate(A * A)
        ILR = _integrate(L * A)

        sr3, _ = _bsum(IR, b3)
        sr23, _ = _bsum(IR2, b3)
        slr3, _ = _bsum(ILR, b3)
        vR3 = np.maximum(sr23 - sr3 * sr3 / cnt3, 0.0)
        num3 = slr3 - sL3 * sr3 / cnt3
        ncc3 = num3 / (np.sqrt(vL3 * vR3) + 1.0)

        sr5, _ = _bsum(IR, b5)
        sr25, _ = _bsum(IR2, b5)
        slr5, _ = _bsum(ILR, b5)
        vR5 = np.maximum(sr25 - sr5 * sr5 / cnt5, 0.0)
        num5 = slr5 - sL5 * sr5 / cnt5
        ncc5 = num5 / (np.sqrt(vL5 * vR5) + 1.0)

        C[d] = ((0.55 * ncc3 + 0.45 * ncc5) * tw).astype(np.float32)

    # Cooperative relaxation in disparity space.
    temps = [0.16, 0.14, 0.12, 0.11, 0.10, 0.10]
    beta = 0.75

    S0 = C - C.max(axis=0, keepdims=True)
    P = np.exp(S0 / temps[0]).astype(np.float32)
    P /= (P.sum(axis=0, keepdims=True) + 1e-12)

    for t in temps[1:]:
        Pp = np.pad(P, ((0, 0), (1, 1), (1, 1)), mode="edge")
        sup = (Pp[:, :-2, 1:-1] + Pp[:, 2:, 1:-1]
               + Pp[:, 1:-1, :-2] + Pp[:, 1:-1, 2:])
        S = C + beta * (0.25 * sup)
        S -= S.max(axis=0, keepdims=True)
        P = np.exp(S / t).astype(np.float32)
        P /= (P.sum(axis=0, keepdims=True) + 1e-12)

    p = P[:, 32, 32].astype(np.float64)
    idx = int(np.argmax(p))
    peak = float(idx)

    if 0 < idx < D - 1:
        a = p[idx - 1]
        b = p[idx]
        c = p[idx + 1]
        den = a - 2.0 * b + c
        if abs(den) > 1e-12:
            delta = 0.5 * (a - c) / den
            if abs(delta) <= 0.75:
                peak = float(idx) + delta

    return float(np.clip(peak, 0.0, 60.0))
