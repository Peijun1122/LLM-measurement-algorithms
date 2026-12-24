import numpy as np
# One-dimensional projections: project tapered events on 8 directions, measure each 1D early-vs-late shift by closed-form 1D Lucas-Kanade on smoothed histograms, fit v from c_theta = v.e_theta; coarse-to-fine re-warping.
def _hann(s): return np.where(np.abs(s) < 1.0, 0.5 * (1.0 + np.cos(np.pi * s)), 0.0)
def estimate(x, y, t, p):
    tc = t - t.mean(); d = tc @ tc + 1e-18; u, v = (tc @ x) / d, (tc @ y) / d
    z = (t == 0).astype(float); wE = (t < 0) + 0.5 * z; wL = (t > 0) + 0.5 * z
    if t.size < 16 or wE.sum() < 5 or wL.sum() < 5: return float(u), float(v)
    Dt = (wL @ t) / wL.sum() - (wE @ t) / wE.sum(); K, nb, half, R = 8, 160, 80.0, 48.0
    th = np.pi * np.arange(K) / K; C, S = np.cos(th), np.sin(th); om = 2.0 * np.pi * np.fft.rfftfreq(nb); rowoff = (np.arange(K) * nb)[:, None]
    for sig in (4.0, 2.5, 1.5, 1.5):
        X = x - u * t; Y = y - v * t; tap = _hann(X / R) * _hann(Y / R)
        Sp = C[:, None] * X + S[:, None] * Y + half; i0 = np.floor(Sp); f = Sp - i0; i0 = i0.astype(np.int64); ok = (i0 >= 0) & (i0 < nb - 1)
        idx = (np.where(ok, i0, 0) + rowoff).ravel(); H = []
        for ww in (tap * wE, tap * wL):
            a = np.where(ok, ww[None, :] / (ww.sum() + 1e-12), 0.0)
            h = np.bincount(idx, (a * (1.0 - f)).ravel(), K * nb) + np.bincount(idx + 1, (a * f).ravel(), K * nb)
            H.append(np.fft.rfft(h.reshape(K, nb), axis=1))
        gk = np.exp(-0.5 * (om * sig) ** 2); Fe, Fl = H[0] * gk, H[1] * gk
        D = np.fft.irfft(Fe - Fl, nb, axis=1); G = np.fft.irfft(1j * om * 0.5 * (Fe + Fl), nb, axis=1)
        den = (G * G).sum(1) + 1e-20; dsh = np.clip((D * G).sum(1) / den, -2.0 * sig, 2.0 * sig); c = dsh / Dt; W = den
        A = np.array([[np.sum(W * C * C), np.sum(W * C * S)], [np.sum(W * C * S), np.sum(W * S * S)]])
        r = np.array([np.sum(W * C * c), np.sum(W * S * c)]); A = A + (1e-9 * np.trace(A) + 1e-30) * np.eye(2)
        s = np.linalg.solve(A, r); u += s[0]; v += s[1]
    return float(u), float(v)
