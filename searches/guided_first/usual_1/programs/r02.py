import numpy as np
from scipy import ndimage as nd


def estimate(A, B, G):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    n = A.shape[0]
    c = (n - 1) / 2.0

    # Remove the fixed camera-side background, then suppress smooth residuals.
    da = A - G
    db = B - G

    def prep(D):
        p = nd.gaussian_filter(D, 0.7) - nd.gaussian_filter(D, 2.8)
        med = np.median(p)
        scale = 1.4826 * np.median(np.abs(p - med)) + 1e-9
        return (p - med) / scale

    pa = prep(da)
    pb = prep(db)

    # Centre-focused, smooth window: wide context but no weight on distant flow.
    y, x = np.mgrid[:n, :n]
    r2 = (x - c) ** 2 + (y - c) ** 2
    w = np.exp(-r2 / (2.0 * 12.5 ** 2))

    a = pa * w
    b = pb * w
    a = a - (a * w).sum() / (w * w).sum() * w
    b = b - (b * w).sum() / (w * w).sum() * w

    FA = np.fft.fft2(a)
    FB = np.fft.fft2(b)
    X = np.conj(FA) * FB

    # Partial whitening: suppress noise-dominated frequencies without the
    # instability of a pure phase-only correlation on dim windows.
    mag = np.abs(X)
    eps = 0.12 * (mag.mean() + 1e-12)
    C = np.fft.fftshift(np.fft.ifft2(X / (mag + eps)).real)

    R = 10
    cy, cx = n // 2, n // 2
    S = C[cy - R:cy + R + 1, cx - R:cx + R + 1]
    jj, ii = np.unravel_index(np.argmax(S), S.shape)
    gy = cy - R + jj
    gx = cx - R + ii

    # Robust local quadratic fit around the correlation peak.
    rad = 2
    pts = []
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            yy, xx = gy + dy, gx + dx
            if 0 <= yy < n and 0 <= xx < n:
                pts.append((dx, dy, C[yy, xx]))
    pts = np.asarray(pts, float)
    dx0, dy0, z = pts[:, 0], pts[:, 1], pts[:, 2]
    M = np.column_stack([np.ones_like(dx0), dx0, dy0,
                         dx0 * dx0, dx0 * dy0, dy0 * dy0])
    coef, *_ = np.linalg.lstsq(M, z, rcond=None)
    c0, c1, c2, c3, c4, c5 = coef
    subx = suby = 0.0
    H = np.array([[2.0 * c3, c4], [c4, 2.0 * c5]])
    rhs = np.array([-c1, -c2])
    try:
        if abs(np.linalg.det(H)) > 1e-12:
            sol = np.linalg.solve(H, rhs)
            subx = float(np.clip(sol[0], -0.75, 0.75))
            suby = float(np.clip(sol[1], -0.75, 0.75))
    except Exception:
        pass

    u = (gx - cx) + subx
    v = (gy - cy) + suby
    return float(np.clip(u, -10.0, 10.0)), float(np.clip(v, -10.0, 10.0))
