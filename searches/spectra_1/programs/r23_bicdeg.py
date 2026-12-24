"""r18 with the continuum degree chosen by the data: the robust fit is done with degree 4 and degree 2, and the two answers are blended with a smooth BIC weight (the weight of degree 4 rises when its two extra terms lower the normalised misfit by more than 2 ln n). r18: r17, but in windows where atmospheric lines cover more than 2% of the pixels the strict Cauchy 3 is used everywhere (missed weak atmospheric lines are likely). r17: Outlier weights targeted: Cauchy scale 3 robust deviations on pixels within 6 px of an atmospheric line (T<0.998) in either frame, 8 elsewhere; telluric variance 0.2. Base r09: r09: r05 but atmospheric lines are handled as extra variance, (KAPPA*(1-T))^2 in each frame, added to an absolute photon-noise variance measured from the high-frequency power, instead of a fixed down-weighting. r05: r04 with both spectra low-passed by the same Wiener filter (signal power from both spectra, noise from the highest frequencies) before the fit. Base: r02 (log-flux template fit, exact Fourier shift of A, B never interpolated, smooth tapers, Cauchy weights) plus a fitted depth scale
of the atmospheric lines in each night (r03), and several starts (the best cross-correlation peaks) refined and judged by the weighted fit misfit: lb(x) = la(x-v) + poly(x) + bB*logT(x) - bA*logT(x-v), so star lines under atmospheric lines
are kept with only a mild down-weighting instead of being masked."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
STEP, FLOOR, RAMP, DEG, TW, LP, KAPPA = 800., .05, 48., 4, .06, "wiener", .2
def hp(y): return y - gaussian_filter1d(y, 12, mode="nearest")
def ramp(u, n):
    t = np.clip(np.minimum(u, n - 1 - u) / RAMP, 0, 1); return np.sin(np.pi * t / 2) ** 2
def fshift(r, v, k, N, n):  # Fourier-shift a detrended zero-padded series; returns value and derivative at x - v
    F = np.fft.rfft(r, N); ph = np.exp(-1j * k * v); return np.fft.irfft(F * ph, N)[:n], np.fft.irfft(1j * k * F * ph, N)[:n]
def lowpass(ys, N):
    n = len(ys[0]); x = np.arange(n); out = []; Fs = []
    for y in ys: t = y[0] + (y[-1] - y[0]) * x / (n - 1); Fs.append((np.fft.rfft(y - t, N), t))
    f = np.fft.rfftfreq(N)
    if LP == "wiener":
        P = sum(np.abs(F) ** 2 for F, _ in Fs) / len(Fs); P = np.convolve(P, np.ones(15) / 15, "same"); N2 = np.median(P[f > .35]); W = np.clip(1 - N2 / np.maximum(P, 1e-30), 0, 1); W = np.convolve(W, np.ones(9) / 9, "same"); W[:5] = 1
    else: W = np.exp(-2 * np.pi ** 2 * LP ** 2 * f ** 2)
    return [np.fft.irfft(F * W, N)[:n] + t for F, t in Fs], N2 / n * np.sum(W ** 2) / len(W)
def estimate(A, B, T):
    A = np.asarray(A, float); B = np.asarray(B, float); T = np.asarray(T, float); n = len(A); x = np.arange(n, dtype=float); N = 2 * n
    Tc = np.clip(T, .05, 1); lt = np.log(Tc); la, lb = np.log(np.maximum(A / Tc, FLOOR)), np.log(np.maximum(B / Tc, FLOOR)); (la, lb), s2 = lowpass([la, lb], N)
    tm = 1 / (1 + ((1 - Tc) / TW) ** 2); tm = np.minimum(tm, np.minimum(np.r_[tm[1:], 1], np.r_[1, tm[:-1]]))
    Tm = np.minimum(Tc, np.minimum(np.r_[Tc[1:], 1], np.r_[1, Tc[:-1]])); vt = (KAPPA * (1 - Tm)) ** 2
    near = np.convolve(Tc < .998, np.ones(13), "same") > 0
    if (Tc < .995).mean() > .02: near[:] = True
    hard = np.exp(-((1 - Tc) / .02) ** 2); hard = hard if hard.mean() > .4 else tm
    h = ramp(x, n) * hard; p, q = hp(la) * h, hp(lb) * h
    c = np.fft.irfft(np.conj(np.fft.rfft(p, N)) * np.fft.rfft(q, N), N); L = np.arange(-95, 96); cc = c[L] / np.maximum(1 - np.abs(L) / n, .3)
    pk = np.flatnonzero((cc[1:-1] > cc[:-2]) & (cc[1:-1] >= cc[2:])) + 1; pk = pk[np.argsort(-cc[pk])][:4]; pk = pk[cc[pk] > .25 * cc[pk[0]]] if len(pk) else [int(cc.argmax())]
    k = 2 * np.pi * np.fft.rfftfreq(N); sl = (la[-1] - la[0]) / (n - 1); ra = la - la[0] - sl * x; rt = lt - lt[0] - (lt[-1] - lt[0]) * x / (n - 1); slt = (lt[-1] - lt[0]) / (n - 1)
    FA = np.fft.rfft(ra, N); FT = np.fft.rfft(rt, N); usetel = (Tc < .98).mean() > .01
    sa, sb = np.exp(la), np.exp(lb); mf = np.mean(1 / np.maximum(sa, FLOOR)); XF = np.polynomial.chebyshev.chebvander(2 * x / n - 1, DEG)
    def fit(v, its, robust, D=DEG):
      X = XF[:, :D + 1]; cpol = np.zeros(D + 1); bA = bB = 0.; u = np.ones(n)
      for it in range(its):
          ph = np.exp(-1j * k * v); y = x - v
          Sa = np.fft.irfft(FA * ph, N)[:n] + la[0] + sl * y; Da = np.fft.irfft(1j * k * FA * ph, N)[:n] + sl
          Ty = np.fft.irfft(FT * ph, N)[:n] + lt[0] + slt * y if usetel else np.zeros(n); Ty = np.where((y >= 0) & (y <= n - 1), Ty, 0)
          wA = ramp(y, n); wB = ramp(x, n)
          var = (1 / np.maximum(sb, FLOOR) + 1 / np.maximum(np.interp(y, x, sa), FLOOR)) * s2 / mf + vt + np.interp(y, x, vt); w = wA * wB / var * u
          model = Sa + X @ cpol + bB * lt - bA * Ty; res = lb - model
          J = np.c_[X, -Da, lt, -Ty] if usetel else np.c_[X, -Da]
          sw = np.sqrt(w); s = np.linalg.lstsq(J * sw[:, None], res * sw, rcond=None)[0]
          cpol += s[:D + 1]; dv = float(np.clip(s[D + 1], -3, 3)); v += dv
          if usetel: bB += s[D + 2]; bA += s[D + 3]
          if robust and it >= 3:
              z = (lb - Sa - X @ cpol - bB * lt + bA * Ty) / np.sqrt(var); sg = 1.4826 * np.median(np.abs(z[wA * wB > 0])) + 1e-12; cs = np.where(near | (np.interp(y, x, near.astype(float), left=0, right=0) > 0), 3., 8.); u = 1 / (1 + (z / (cs * sg)) ** 2)
          if abs(dv) < 1e-6 and it > 6: break
      chi = np.sum(w * (lb - Sa - X @ cpol - bB * lt + bA * Ty) ** 2) / np.sum(w)
      if not robust: return v, chi
      r = (lb - Sa - X @ cpol - bB * lt + bA * Ty) + X[:, 3:] @ cpol[3:]; sw = np.sqrt(w); M = J * sw[:, None]; rr = r * sw; keep = [c for c in range(J.shape[1]) if c not in (3, 4)]
      c4 = np.sum((rr - M @ np.linalg.lstsq(M, rr, rcond=None)[0]) ** 2); c2 = np.sum((rr - M[:, keep] @ np.linalg.lstsq(M[:, keep], rr, rcond=None)[0]) ** 2)
      ne = max((w > .5 * w.max()).sum(), 50); return v, (c2 - c4) / (c4 / (ne - J.shape[1])) - 2 * np.log(ne)
    best = min((fit(float(L[j]), 6, False) for j in pk), key=lambda t: t[1])
    v4, d = fit(best[0], 14, True); g = 1 / (1 + np.exp(-np.clip(d, -60, 60) / 2))
    if g > .999: return v4 * STEP
    v2 = fit(v4, 12, True, 2)[0]; return (g * v4 + (1 - g) * v2) * STEP
