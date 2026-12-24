import numpy as np
import scipy.fft as _fft
# Contrast maximisation of per-polarity Gaussian-smoothed images of warped events (final sigma 0.7 px), Fourier-domain gradient/Hessian Newton on multi-resolution grids.
# Centre windows (Gaussian at warped t=0 positions): R=20 coarse-to-fine from a cross-correlation start; R=12 restarted from the R=20 answer at sigma 2 then sigma 0.7; R=8 warm from R=12.
# Soft Lepski rule (sandwich covariance H^-1 J H^-1): widest window that agrees with all narrower ones, blended smoothly.
# r12 + the R=12 and R=8 solves are penalised towards the next wider answer (Tikhonov term 0.2 * mean Hessian curvature, 4 Newton steps):
# shrinks the narrow answers mostly along their poorly determined (aperture) direction instead of relying on early stopping.
# r11 + (a) fine-level objective summed over two bilinear grids offset by half a pixel (less interpolation noise), (b) smooth taper of event weight from 24 px to the 32 px patch border on unwarped position.
_KAPPA, _TAU = 3.0, 5.0
_G = {}
_B0, _B1 = 24.0, 32.0
_NS = (24, 32, 40, 48, 64, 80, 96)


def _grid(N):
    if N not in _G:
        k = 2.0 * np.pi * np.fft.fftfreq(N); kr = 2.0 * np.pi * np.fft.rfftfreq(N)
        RX = np.broadcast_to(kr[None, :], (N, kr.size)).copy(); RY = np.broadcast_to(k[:, None], (N, kr.size)).copy(); RW = np.ones(kr.size) * 2.0; RW[0] = 1.0
        if N % 2 == 0: RW[-1] = 1.0
        _G[N] = (RX, RY, RW, RX ** 2 + RY ** 2, RX * RX * RW, RX * RY * RW, RY * RY * RW)
    return _G[N]


def _taper(z):
    # smooth fall-off towards the patch border on the event's own (unwarped) position, so events entering or leaving the crop count gradually
    a = np.clip((np.abs(z) - _B0) / (_B1 - _B0), 0.0, 1.0); return 1.0 - a * a * (3.0 - 2.0 * a)


def _idx(X, Y, N):
    a = X + N / 2; b = Y + N / 2; i = np.floor(a); j = np.floor(b); fa = a - i; fb = b - j
    ok = (i >= 0) & (j >= 0) & (i < N - 1) & (j < N - 1); k = (j * N + i).astype(np.int64); k[~ok] = 0
    return k, ((1 - fa) * (1 - fb) * ok, fa * (1 - fb) * ok, (1 - fa) * fb * ok, fa * fb * ok)


def _splat(k, c, W, N):
    M = N * N; return [(np.bincount(k, c[0] * w, M) + np.bincount(k + 1, c[1] * w, M) + np.bincount(k + N, c[2] * w, M) + np.bincount(k + N + 1, c[3] * w, M)).reshape(N, N) for w in W]


def _gather(I, k, c, N):
    f = I.ravel(); return f[k] * c[0] + f[k + 1] * c[1] + f[k + N] * c[2] + f[k + N + 1] * c[3]


def _init(x, y, t, R=None):
    e = t < 0; l = ~e; N = 48
    if e.sum() < 5 or l.sum() < 5: return 0.0, 0.0
    W = np.ones(t.size) if R is None else np.exp(-0.5 * (x * x + y * y) / R ** 2)
    ke, ce = _idx(x[e] / 2, y[e] / 2, N); kl, cl = _idx(x[l] / 2, y[l] / 2, N); A = _splat(ke, ce, [W[e]], N)[0]; B = _splat(kl, cl, [W[l]], N)[0]
    K2 = _grid(N)[3]; C = np.fft.irfft2(np.fft.rfft2(B) * np.conj(np.fft.rfft2(A)) * np.exp(-0.5 * K2), (N, N))
    m = 9; C = np.fft.fftshift(C)[N // 2 - m:N // 2 + m + 1, N // 2 - m:N // 2 + m + 1]
    j, i = np.unravel_index(np.argmax(C), C.shape); dt = t[l].mean() - t[e].mean()
    return 2.0 * (i - m) / dt, 2.0 * (j - m) / dt


_FULL = ((4.0, 4, 1), (4.0, 2, 1), (2.0, 2, 2), (0.7, 1, 2))
_FINE = ((0.7, 1, 2),)
_S2 = ((2.0, 2, 2),)


def _solve(x, y, t, pq, u, v, R, sched, Tm, ref=None, rho=0.0):
    # pq: polarity index 0/1 per event. Keep only events with non-negligible window weight at the starting velocity
    d2 = (x - u * t) ** 2 + (y - v * t) ** 2; keep = d2 < (3.2 * R) ** 2
    x = x[keep]; y = y[keep]; t = t[keep]; pq = pq[keep]; tt = t * t
    bt = _taper(x) * _taper(y)
    if t.size < 6: return u, v, np.eye(2) * 1e6, 0.0
    ext = np.sqrt(d2[keep].max()) + 4.0; J = np.eye(2) * 1e-12
    for sig, h, it in sched:
        need = 2.0 * (ext + 3 * sig) / h + 2; N = min(next((n for n in _NS if n >= need), 96), 96 // h)
        RX, RY, RW, K2, WXX, WXY, WYY = _grid(N); M = N * N; Gr = np.exp(-K2 * (sig / h) ** 2).astype(np.float32); G = Gr * RW.astype(np.float32); xs = x / h; ys = y / h
        RX32 = RX.astype(np.float32); RY32 = RY.astype(np.float32)
        for n_ in range(it):
            last = n_ == it - 1 and h == 1
            X = xs - u * t / h; Y = ys - v * t / h; w = bt * np.exp(-0.5 * (X * X + Y * Y) * (h * h) / R ** 2)
            g = np.zeros(2); H = np.zeros((2, 2)); F = 0.0; Jg = None
            for off in ((0.0, 0.0), (0.5, 0.5)) if h == 1 else ((0.0, 0.0),):
                k, c = _idx(X + off[0], Y + off[1], N); kk = k + pq * M
                I = np.empty((3, 2 * M))
                for q, ws in enumerate((w, w * t, w * tt)):
                    I[q] = np.bincount(kk, c[0] * ws, 2 * M) + np.bincount(kk + 1, c[1] * ws, 2 * M) + np.bincount(kk + N, c[2] * ws, 2 * M) + np.bincount(kk + N + 1, c[3] * ws, 2 * M)
                A, B, C = _fft.rfft2(I.reshape(3, 2, N, N).astype(np.float32))
                sw = np.bincount(pq, w, 2) ** 2 + 1e-12
                F += float(np.sum(np.sum((A.real ** 2 + A.imag ** 2) * G, axis=(1, 2)) / sw))
                cA = np.conj(A); cAB = ((cA * B).imag * G).sum(0); Q = (B.real ** 2 + B.imag ** 2 - (cA * C).real).sum(0) * Gr
                g += -2.0 * np.array([np.sum(cAB * RX32, dtype=np.float64), np.sum(cAB * RY32, dtype=np.float64)])
                hxy = np.sum(Q * WXY); H += 2.0 * np.array([[np.sum(Q * WXX), hxy], [hxy, np.sum(Q * WYY)]])
                if last:
                    Gs = Gr * A * np.float32(M)
                    D = _fft.irfft2(np.stack([Gs * (-1j * RX32), Gs * (-1j * RY32)]), s=(N, N)).reshape(2, 2 * M).astype(np.float64)
                    gx = 2.0 * w * t * _gather(D[0], kk, c, N); gy = 2.0 * w * t * _gather(D[1], kk, c, N)
                    Jg = (gx, gy) if Jg is None else (Jg[0] + gx, Jg[1] + gy); gx, gy = Jg; J = np.array([[gx @ gx, gx @ gy], [gx @ gy, gy @ gy]]) / (h * h)
            g = g / h; H = H / (h * h)
            if ref is not None:
                lp = rho * 0.5 * np.abs(np.trace(H)); g = g - lp * np.array([u - ref[0], v - ref[1]]); H = H - lp * np.eye(2)
            lam, V = np.linalg.eigh(H); lam = -np.maximum(np.abs(lam), 1e-6 * np.abs(lam).max() + 1e-300)
            s = -(V @ ((V.T @ g) / lam)); nr = np.hypot(*s); s = s * min(1.0, (sig / Tm) / (nr + 1e-12)); u += s[0]; v += s[1]
    Hi = V @ np.diag(1.0 / lam) @ V.T; return u, v, Hi @ J @ Hi + 1e-6 * np.eye(2), F


def estimate(x, y, t, p):
    x = np.asarray(x, float); y = np.asarray(y, float); t = np.asarray(t, float)
    if t.size < 16: return 0.0, 0.0
    Tm = np.abs(t).max() + 1e-9; pols = (np.asarray(p) <= 0).astype(np.int64)
    u, v = _init(x, y, t)
    uw, vw, Cw, _ = _solve(x, y, t, pols, u, v, 20.0, _FULL, Tm)
    c1 = _solve(x, y, t, pols, uw, vw, 12.0, _S2, Tm); pass
    c = c1
    um, vm, Cm, _ = _solve(x, y, t, pols, c[0], c[1], 12.0, ((0.7, 1, 4),), Tm, (uw, vw), 0.2)
    un, vn, Cn, _ = _solve(x, y, t, pols, um, vm, 8.0, ((0.7, 1, 4),), Tm, (um, vm), 0.2)
    res = [(uw, vw, Cw), (um, vm, Cm), (un, vn, Cn)]
    out = np.zeros(2); rem = 1.0
    for a in range(len(res)):
        ua = np.array(res[a][:2]); pa = 1.0
        for b in range(a + 1, len(res)):
            d = ua - np.array(res[b][:2]); c2_ = d @ np.linalg.solve(res[b][2], d); pa *= 1.0 / (1.0 + np.exp(min((c2_ - _KAPPA ** 2) / _TAU, 50.0)))
        if a == len(res) - 1: pa = 1.0
        out += rem * pa * ua; rem *= 1.0 - pa
    return float(out[0]), float(out[1])
