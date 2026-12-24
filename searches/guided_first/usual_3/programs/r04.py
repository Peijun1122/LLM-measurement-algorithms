import numpy as np
from scipy import ndimage as nd


def _phase_init(a, b):
    # Central 64 x 64 crop with a Hann taper, phase-only correlation.
    n = a.shape[0]
    lo = (n - 64) // 2
    ca = a[lo:lo + 64, lo:lo + 64].astype(float, copy=True)
    cb = b[lo:lo + 64, lo:lo + 64].astype(float, copy=True)
    ca -= ca.mean()
    cb -= cb.mean()
    w = np.outer(np.hanning(64), np.hanning(64))
    FA = np.fft.fft2(ca * w)
    FB = np.fft.fft2(cb * w)
    F = np.conj(FA) * FB
    C = np.fft.fftshift(np.fft.ifft2(F / (np.abs(F) + 1e-9)).real)

    c0 = 32
    R = 12
    sub = C[c0 - R:c0 + R + 1, c0 - R:c0 + R + 1]
    jj, ii = np.unravel_index(np.argmax(sub), sub.shape)
    j, i = c0 - R + jj, c0 - R + ii

    j0, i0 = max(j - 1, 0), max(i - 1, 0)
    P = np.maximum(C[j0:j + 2, i0:i + 2], 0.0)
    yy, xx = np.mgrid[j0:j0 + P.shape[0], i0:i0 + P.shape[1]]
    s = float(P.sum()) + 1e-12
    du = float((P * xx).sum() / s) - c0
    dv = float((P * yy).sum() / s) - c0
    if not (np.isfinite(du) and np.isfinite(dv)):
        du = float(i - c0)
        dv = float(j - c0)
    return float(np.clip(du, -9.5, 9.5)), float(np.clip(dv, -9.5, 9.5))


def _corr24(a_full, b_full, u_roi, v_roi, Yg, Xg, lo):
    # Central 24 x 24 correlation after warping B by the current field.
    bs = nd.spline_filter(b_full, order=3, mode='nearest')
    bw = nd.map_coordinates(bs, [Yg + v_roi, Xg + u_roi],
                            order=3, prefilter=False, mode='nearest')
    a24 = a_full[52:76, 52:76]
    b24 = bw[52 - lo:76 - lo, 52 - lo:76 - lo]
    amp = a24 - a24.mean()
    bmp = b24 - b24.mean()
    den = np.sqrt(float((amp * amp).sum()) * float((bmp * bmp).sum()))
    if den < 1e-12:
        return -1.0
    return float((amp * bmp).sum() / den)


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]

    # Remove the camera-side static scene, residual illumination and noise.
    a = A - G
    b = B - G
    a -= np.median(a)
    b -= np.median(b)
    a = a - nd.gaussian_filter(a, 8.0)
    b = b - nd.gaussian_filter(b, 8.0)
    a = nd.gaussian_filter(a, 0.55)
    b = nd.gaussian_filter(b, 0.55)

    u0, v0 = _phase_init(a, b)

    # Work on a central 64 x 64 field, sufficient context around the centre.
    lo, hi = 32, 96
    Yr, Xr = np.mgrid[lo:hi, lo:hi].astype(float)
    u = np.full((64, 64), u0, float)
    v = np.full((64, 64), v0, float)

    # Multi-scale robust demons / optical-flow refinement.
    stages = ((3.0, 3.0, 14, 0.055, 0.55),
              (1.5, 2.0, 12, 0.080, 0.50),
              (0.70, 1.25, 11, 0.115, 0.42))

    for sig, reg, iters, g0, cap in stages:
        ast = nd.gaussian_filter(a, sig)
        bst = nd.gaussian_filter(b, sig)
        ast = (ast - ast.mean()) / (np.sqrt(np.mean(ast * ast)) + 1e-9)
        bst = (bst - bst.mean()) / (np.sqrt(np.mean(bst * bst)) + 1e-9)

        aroi = ast[lo:hi, lo:hi]
        gy_a, gx_a = np.gradient(aroi)
        bspl = nd.spline_filter(bst, order=3, mode='nearest')
        g02 = g0 * g0

        for _ in range(iters):
            bw = nd.map_coordinates(bspl, [Yr + v, Xr + u],
                                    order=3, prefilter=False, mode='nearest')
            gy_b, gx_b = np.gradient(bw)
            gx = 0.5 * (gx_a + gx_b)
            gy = 0.5 * (gy_a + gy_b)
            d = aroi - bw
            robust = 1.0 / (1.0 + (d / 2.5) ** 2)
            g2 = gx * gx + gy * gy + g02
            du = robust * gx * d / g2
            dv = robust * gy * d / g2
            du = np.clip(du, -cap, cap)
            dv = np.clip(dv, -cap, cap)
            du = nd.gaussian_filter(du, reg, mode='nearest')
            dv = nd.gaussian_filter(dv, reg, mode='nearest')
            u += du
            v += dv
            u = np.clip(u, -11.5, 11.5)
            v = np.clip(v, -11.5, 11.5)

    # Verify that the local field actually improves central alignment.
    # A blend back to the global phase solution guards against noise drift.
    best_alpha = 0.0
    best_c = _corr24(a, b, u, v, Yr, Xr, lo) if False else -2.0
    del best_c
    best_c = _corr24(a, b,
                     np.full_like(u, u0), np.full_like(v, v0),
                     Yr, Xr, lo)
    best_alpha = 0.0
    for alpha in (0.25, 0.5, 0.75, 1.0):
        uu = u0 + alpha * (u - u0)
        vv = v0 + alpha * (v - v0)
        cc = _corr24(a, b, uu, vv, Yr, Xr, lo)
        if cc > best_c:
            best_c = cc
            best_alpha = alpha

    ufin = u0 + best_alpha * (u - u0)
    vfin = v0 + best_alpha * (v - v0)

    # Central 10 x 10 pixels around the midpoint between pixels 63 and 64.
    cx0 = 59 - lo
    cx1 = 69 - lo
    uu = float(ufin[cx0:cx1, cx0:cx1].mean())
    vv = float(vfin[cx0:cx1, cx0:cx1].mean())
    return uu, vv
