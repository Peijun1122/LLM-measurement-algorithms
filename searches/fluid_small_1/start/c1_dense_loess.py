import numpy as np
# idea: dense field of many small deformed-window correlations, validated, then robust locally weighted linear regression (LOESS) evaluated at the centre
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view as swv

W, ST = 16, 4

def _p3(l, m, r):
    d = l - 2*m + r
    return 0.0 if d >= 0 else float(np.clip(0.5*(l - r)/d, -0.5, 0.5))

def _init(A, B, s=8.0, R=8):
    n, m = A.shape
    y, x = np.mgrid[:n, :m]
    w = np.exp(-((x-(m-1)/2)**2 + (y-(n-1)/2)**2)/(2*s*s))
    a = (A - A.mean())*w; b = B - B.mean()
    c = np.fft.fftshift(np.fft.ifft2(np.conj(np.fft.fft2(a))*np.fft.fft2(b)).real)
    S = c[n//2-R:n//2+R+1, m//2-R:m//2+R+1]
    i, j = np.unravel_index(np.argmax(S), S.shape)
    i = min(max(i, 1), 2*R-1); j = min(max(j, 1), 2*R-1)
    return j-R+_p3(S[i, j-1], S[i, j], S[i, j+1]), i-R+_p3(S[i-1, j], S[i, j], S[i+1, j])

def _corr(a, b, R=4):
    wa = swv(a, (W, W))[::ST, ::ST]; wb = swv(b, (W, W))[::ST, ::ST]
    wa = wa - wa.mean((-1, -2), keepdims=True); wb = wb - wb.mean((-1, -2), keepdims=True)
    c = np.fft.irfft2(np.conj(np.fft.rfft2(wa, s=(2*W, 2*W)))*np.fft.rfft2(wb, s=(2*W, 2*W)), s=(2*W, 2*W))
    c = np.roll(c, (R, R), axis=(-2, -1))[..., :2*R+1, :2*R+1]
    g, h = c.shape[:2]
    i, j = np.divmod(c.reshape(g, h, -1).argmax(-1), 2*R+1)
    i = np.clip(i, 1, 2*R-1); j = np.clip(j, 1, 2*R-1)
    G, H = np.meshgrid(np.arange(g), np.arange(h), indexing='ij')
    cm = c[G, H, i, j]
    def p3(l, mm, r):
        d = l - 2*mm + r
        return np.where(d < 0, np.clip(0.5*(l-r)/np.where(d < 0, d, -1.0), -.5, .5), 0.0)
    du = j - R + p3(c[G, H, i, j-1], cm, c[G, H, i, j+1])
    dv = i - R + p3(c[G, H, i-1, j], cm, c[G, H, i+1, j])
    q = cm/(np.sqrt((wa**2).sum((-1, -2))*(wb**2).sum((-1, -2))) + 1e-9)
    return du, dv, q

def estimate(A, B):
    A = np.asarray(A, float); B = np.asarray(B, float)
    n, m = A.shape
    Y, X = np.mgrid[:n, :m].astype(float)
    gr = np.arange(0, n-W+1, ST) + (W-1)/2; gcn = np.arange(0, m-W+1, ST) + (W-1)/2
    u0, v0 = _init(A, B)
    GU = np.full((len(gr), len(gcn)), u0); GV = np.full_like(GU, v0)
    cy = (Y-(W-1)/2)/ST; cx = (X-(W-1)/2)/ST
    for it in range(3):
        U = nd.map_coordinates(GU, [cy, cx], order=1, mode='nearest')
        V = nd.map_coordinates(GV, [cy, cx], order=1, mode='nearest')
        bw = nd.map_coordinates(B, [Y+V, X+U], order=3, mode='nearest')
        du, dv, q = _corr(A, bw)
        MU = GU + du; MV = GV + dv
        bad = q < 0.1
        for F in (MU, MV):
            med = nd.median_filter(F, 3, mode='nearest'); res = np.abs(F - med)
            bad |= res/(nd.median_filter(res, 3, mode='nearest') + 0.15) > 2.5
        MU = np.where(bad, nd.median_filter(MU, 3, mode='nearest'), MU)
        MV = np.where(bad, nd.median_filter(MV, 3, mode='nearest'), MV)
        if it < 2:
            GU = nd.gaussian_filter(MU, 0.7, mode='nearest'); GV = nd.gaussian_filter(MV, 0.7, mode='nearest')
    GY, GX = np.meshgrid(gr, gcn, indexing='ij')
    dx = ((GX-(m-1)/2)/10).ravel(); dy = ((GY-(n-1)/2)/10).ravel()
    w0 = (np.exp(-(dx*dx+dy*dy)*100/(2*6.0**2))*np.clip(q, 0, None)*(~bad)).ravel()
    if w0.sum() <= 0:
        w0 = np.exp(-(dx*dx+dy*dy)*100/(2*6.0**2))
    Xd = np.column_stack([np.ones_like(dx), dx, dy]); D = np.column_stack([MU.ravel(), MV.ravel()])
    lam = np.diag([0, 1, 1])*0.05*w0.sum() + 1e-12*np.eye(3)
    w = w0.copy()
    for _ in range(4):
        coef = np.linalg.solve(Xd.T @ (Xd*w[:, None]) + lam, Xd.T @ (D*w[:, None]))
        r = np.linalg.norm(D - Xd @ coef, axis=1)
        sc = 1.4826*np.median(r[w0 > 0.1*w0.max()]) + 0.05
        w = w0/(1+(r/(2.5*sc))**2)
    return float(coef[0, 0]), float(coef[0, 1])
