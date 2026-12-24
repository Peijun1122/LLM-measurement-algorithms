import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def estimate(L, R):
    L = np.asarray(L, dtype=np.float32)
    R = np.asarray(R, dtype=np.float32)

    # ---- coarse SAD on a 15x15 central window ----
    r0, r1 = 25, 40
    c0, c1 = 25, 40
    w = 15
    Lp = L[r0:r1, c0:c1]
    Rwin = sliding_window_view(R[r0:r1, :], w, axis=1)[:, 29:90, :].transpose(1, 0, 2)
    cost = np.abs(Rwin - Lp[None, :, :]).sum(axis=(1, 2))
    j = int(np.argmin(cost))
    d0 = 60 - j

    # ---- narrow band around d0 ----
    dmin = max(0, d0 - 8)
    dmax = min(60, d0 + 8)
    ds = np.arange(dmin, dmax + 1, dtype=np.int32)
    Dn = ds.size

    cc = np.arange(65, dtype=np.int32)
    idx = cc[:, None] + 64 - ds[None, :]          # (65, Dn)
    Rs = R[:, idx]                                # (65,65,Dn)
    C0 = np.abs(L[:, :, None] - Rs)

    # ---- 5x5 box aggregation of the cost ----
    k = 2
    Dp = np.pad(C0, ((k, k), (k, k), (0, 0)), mode='edge')
    S = np.zeros((Dp.shape[0] + 1, Dp.shape[1] + 1, Dn), dtype=np.float64)
    S[1:, 1:, :] = np.cumsum(np.cumsum(Dp.astype(np.float64), axis=0), axis=1)
    s = 2 * k + 1
    C = (S[s:s + 65, s:s + 65, :] - S[0:65, s:s + 65, :]
         - S[s:s + 65, 0:65, :] + S[0:65, 0:65, :]).astype(np.float32)

    P1 = 60.0
    P2 = 400.0
    INF = 1e9

    # ---- horizontal scanline DP (left -> right) ----
    Agg = np.empty_like(C)
    prev = C[:, 0, :].copy()
    Agg[:, 0, :] = prev
    for col in range(1, 65):
        mn = prev.min(axis=1, keepdims=True)
        left = np.empty_like(prev); left[:, 0] = INF; left[:, 1:] = prev[:, :-1]
        right = np.empty_like(prev); right[:, -1] = INF; right[:, :-1] = prev[:, 1:]
        best = np.minimum(np.minimum(prev, left + P1), right + P1)
        np.minimum(best, mn + P2, out=best)
        cur = C[:, col, :] + best - mn
        Agg[:, col, :] = cur
        prev = cur

    # ---- vertical scanline DP (top -> bottom) ----
    Vagg = np.empty_like(Agg)
    prev = Agg[0].copy()
    Vagg[0] = prev
    for row in range(1, 65):
        mn = prev.min(axis=1, keepdims=True)
        up = np.empty_like(prev); up[:, 0] = INF; up[:, 1:] = prev[:, :-1]
        dn = np.empty_like(prev); dn[:, -1] = INF; dn[:, :-1] = prev[:, 1:]
        best = np.minimum(np.minimum(prev, up + P1), dn + P1)
        np.minimum(best, mn + P2, out=best)
        cur = Agg[row] + best - mn
        Vagg[row] = cur
        prev = cur

    # ---- pick disparity at the centre, subpixel parabola ----
    cost_c = Vagg[32, 32, :] + Agg[32, 32, :]
    kk = int(np.argmin(cost_c))
    delta = 0.0
    if 0 < kk < Dn - 1:
        a, b, c3 = cost_c[kk - 1], cost_c[kk], cost_c[kk + 1]
        den = a - 2.0 * b + c3
        if den > 1e-9:
            delta = 0.5 * (a - c3) / den
            delta = max(-0.5, min(0.5, delta))
    return float(dmin + kk + delta)
