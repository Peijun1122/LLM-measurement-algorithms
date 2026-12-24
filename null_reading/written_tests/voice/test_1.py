"""Error test for programs that measure the pitch of a voice (semitones above 100 Hz), by substitution.
The voice in the window is split into the part that repeats with the vocal folds and the rest (background, breath, echo).  The cycle of
the repeating part is put back at a new, known rate, with its own loudness course per partial, on top of the rest of the same recording."""
import numpy as np
from scipy.signal import firwin
FS, N, L, S0, C = 16000., 1600, 6400, 2400, 3200          # C: the asked moment inside xw
LO, HI = 12 * np.log2(.65), 24.0                          # 65 and 400 Hz in semitones
EDGE = firwin(129, .9)                                    # one upper end, 7200 Hz, for all versions: it does not tell the change of speed
HZ = lambda q: 100. * 2 ** (float(np.ravel(q)[0]) / 12)
ST = lambda f: 12 * np.log2(f / 100.)

def _pack(r, xw, n=None):
    return {**r, "x": xw[S0:S0 + N].copy(), "xw": xw, "n": np.array(r["n"] if n is None else n, float)}

def _interp(y, t):
    """band-limited reading of y at the times t (windowed sinc, 48 samples), reflected at the ends"""
    i = np.floor(t).astype(int); o = np.arange(-23, 25); d = (t - i)[:, None] - o
    w = np.sinc(d) * np.cos(np.pi * np.clip(d / 49., -.5, .5)) ** 2
    k = i[:, None] + o; P = 2 * (len(y) - 1); k = np.abs(k) % P; k = np.where(k >= len(y), P - k, k)
    return (y[k] * w).sum(1)

def _speed(r, ratio, shift=0.):
    """play the sound faster by ratio around the asked moment: every frequency times ratio, whatever it is"""
    if ratio > 1:                                         # nothing may fold back at the upper end
        h = firwin(129, .985 / ratio); xw, n = np.convolve(r["xw"], h, "same"), np.convolve(r["n"], h, "same")
    else: xw, n = r["xw"], r["n"]
    t = np.arange(L) - C; m = np.arange(N) - N // 2
    y, z = _interp(xw, C + shift + ratio * t), _interp(n, N // 2 + shift + ratio * m)
    return _pack(r, np.convolve(y, EDGE, "same"), np.convolve(z, EDGE, "same"))

# ---------------------------------------------------------------- the rate at which the voice is cut, from the longer stretch
def _track(xw, g):
    """course of the pitch in xw: normalised correlation of 30 ms pieces, best path; g (Hz) has a small say. Returns f at the frame times."""
    lags = np.arange(38, 252); W = 480; T = np.arange(C - 1600, C + 1601, 100); E = np.zeros((len(T), len(lags)))
    y = np.convolve(xw, firwin(65, 1500 / 8000.), "same")
    for j, c in enumerate(T):
        for i, k in enumerate(lags):
            a = c - (W + k) // 2; u, v = y[a:a + W], y[a + k:a + k + W]
            E[j, i] = u @ v / np.sqrt((u @ u) * (v @ v) + 1e-12)
    loud = np.array([np.sqrt(np.mean(y[c - 240:c + 240] ** 2)) for c in T]); wt = np.clip(loud / (loud[len(T) // 2] + 1e-12), .05, 1.)
    p = np.pad(E, ((0, 0), (1, 1)), constant_values=2.); top = (E >= p[:, :-2]) & (E >= p[:, 2:]); top[:, 1:] |= top[:, :-1].copy(); top[:, :-1] |= top[:, 1:].copy()      # a period is a summit, not a flank
    s = ST(FS / lags); G = (E - .0006 * (lags - 38) - .2 * ~top) * wt[:, None] - .1 * np.minimum(np.abs(s - ST(g)), 6) / 6
    J = np.minimum(.12 * np.abs(s[:, None] - s[None]), .6); D = G[0].copy(); B = []
    for j in range(1, len(T)): Q = D[:, None] - J; B.append(Q.argmax(0)); D = Q.max(0) + G[j]
    p = [int(D.argmax())]
    for b in B[::-1]: p.append(int(b[p[-1]]))
    return T, FS / lags[np.array(p[::-1])]

def _phase(f, a, c, tau):
    """cycles since the centre, and rate, for log2-course a (octaves per s) and c"""
    fr = f * 2 ** np.clip(a * tau + c * tau ** 2, -.8, .8); ph = np.cumsum(fr) / FS; return ph - ph[N // 2], fr

def _basis(ph, H, tau, order):
    P = np.stack([np.polynomial.legendre.Legendre.basis(k)(tau / .05) for k in range(order)]); a = 2 * np.pi * np.outer(np.arange(1, H + 1), ph)
    return np.concatenate([(np.cos(a)[:, None] * P).reshape(-1, N), (np.sin(a)[:, None] * P).reshape(-1, N)]).T, P

def _fit(B, y):
    G = B.T @ B; G[np.diag_indices_from(G)] *= 1 + 1e-4; return np.linalg.solve(G, B.T @ y)

def _cut(r, guess):
    """course of the pitch in x: path in xw, then the least rest over rate and slope"""
    x = r["x"]; tau = (np.arange(N) - N // 2) / FS; T, F = _track(r["xw"], HZ(guess)); j = len(T) // 2; f = F[j]
    k = np.abs(T - C) <= 500; k &= np.abs(ST(F) - ST(f)) < 4; a = np.polyfit((T[k] - C) / FS, np.log2(F[k]), 1)[0] if k.sum() > 3 else 0.; a = float(np.clip(a, -5, 5))
    y = np.convolve(r["xw"], firwin(65, 2000 / 8000.), "same")[S0:S0 + N]; d = np.hanning(N) ** .5
    def rest(f, a): B = _basis(_phase(f, a, 0, tau)[0], max(2, int(1500 / f)), tau, 1)[0] * d[:, None]; z = y * d; return z @ z - z @ B @ _fit(B, z)
    for sf, sa in ((.02, 1.), (.008, .5), (.003, .2)):
        c = [(rest(f * 2 ** (i * sf), a + q * sa), i, q) for i in (-2, -1, 0, 1, 2) for q in (-1, 0, 1)]; _, i, q = min(c); f, a = f * 2 ** (i * sf), a + q * sa
    return f, a, tau

def _smooth(p, w): return np.convolve(np.pad(p, w, "reflect"), np.ones(2 * w + 1) / (2 * w + 1), "valid")

def _split(r, guess, rng, times=1):
    """x = repeating part (coefficients per partial) + rest; the places in the rest that the fit has emptied are filled with the background n, coloured like the rest"""
    x = r["x"] - np.mean(r["x"]); f, a, tau = _cut(r, guess); f = f * times; ph, _ = _phase(f, a, 0, tau); H = max(3, int(min(5000., 7000.) / f)); O = int(np.clip(round(f / 32.), 3, 6)); B, P = _basis(ph, H, tau, O)
    c = _fit(B, x); e = x - B @ c; lost = B.shape[1] / N
    X = lambda z: np.abs(np.fft.rfft(z * np.hanning(N))) ** 2
    w = 20; fr = np.arange(N // 2 + 1) * FS / N; gone = np.where(fr < (H + .5) * f, min(.8, 10. * O / f + .02), 0.)          # part of the band that the fit takes away
    Se = _smooth(X(e), w) / (1 - gone); n = r["n"] - np.mean(r["n"]); n = np.roll(n, int(rng.integers(N))) if rng.random() < .5 else n[::-1]; Sn = _smooth(X(n), w)
    z = np.fft.irfft(np.fft.rfft(n) * np.sqrt(Se / (Sn + 1e-9 * Sn.max() + 1e-20)), N); cz = _fit(B, z); e = e + B @ cz
    K = c.reshape(2, H, O); Kz = cz.reshape(2, H, O); v = 1 / (2. * np.arange(O) + 1); p = (K ** 2 * v).sum((0, 2)); q = (Kz ** 2 * v).sum((0, 2)); q = _smooth(q, min(3, H - 1))
    g = np.sqrt(np.clip(1 - q / (p + 1e-20), 0, 1))                                                                      # the background inside a partial is not voice
    K = K * g[None, :, None]; p = (K ** 2 * v).sum((0, 2)); h = np.arange(1, H + 1)
    if times == 1:                                        # nearly all of the voice in every second (third) partial: the cut was two (three) cycles long, and the rate put back would not be the pitch
        for k in (2, 3):
            if p[h % k > 0].sum() < .02 * p.sum() and f * k < 420: return _split(r, guess, rng, k)
    return f, a, tau, K, P, e

def substitute(r, guess, rng):
    """the same voice and the same background, the vocal folds at a new known rate.  At the asked moment partial h runs at exactly h times the new rate, and at every moment the common rate of the partials is the new one, whatever the cut"""
    f, a, tau, K, P, e = _split(r, guess, rng); q0 = ST(f); d = rng.uniform(.7, 2.5) * rng.choice([-1, 1])
    if not LO + .3 < q0 + d < HI - .3: d = -d
    qs = float(np.clip(q0 + d, LO + .2, HI - .2)); fs = HZ(qs); ph, _ = _phase(fs, a, 0, tau); y = np.zeros(N)
    A = np.einsum("hk,kt->ht", K[0], P); D = np.einsum("hk,kt->ht", K[1], P); m = np.hypot(A, D); hh = np.arange(1, len(m) + 1)[:, None]
    # phase of each partial: it wanders as in the recording (movement of the mouth), after the common drift, h times one rate, is taken out at every moment, and stands still at the asked moment
    w = np.unwrap(np.arctan2(A, D), axis=1); th = w[:, N // 2].copy(); s = np.clip(np.gradient(w, axis=1), -.03, .03); W = m ** 2 + 1e-20
    s -= hh * (W * hh * s).sum(0) / (W * hh ** 2).sum(0); s -= s[:, [N // 2]] * np.exp(-(tau / .004) ** 2); w = np.cumsum(s, 1); w -= w[:, [N // 2]]
    for h in range(K.shape[1]):
        if (h + 1) * fs < 7600: y += m[h] * np.sin(2 * np.pi * (h + 1) * ph + th[h] + w[h])
    xw = r["xw"].copy(); xw[S0:S0 + N] = y + e + np.mean(r["x"]); return _pack(r, xw), np.array([qs])

# ---------------------------------------------------------------- known changes of the recording itself
def prepare(r, rng):
    """read half a sample beside the old samples: same pitch (moment moved by 0.03 ms), same softness as after a change of speed"""
    return _speed(r, 1., float(rng.choice([-.5, .5])))

def _step(guess, lo, hi, rng):
    d = rng.uniform(lo, hi) * rng.choice([-1, 1]); g = float(np.ravel(guess)[0]); return -d if not LO + .5 < g + d < HI - .5 else d

def balance(r, guess, rng):
    """no balanced state exists: one known change of speed"""
    d = _step(guess, .5, 1.5, rng); return _speed(r, 2 ** (d / 12)), 1., np.array([d])

def halves(r0, rng): return None                          # the random error is in the material, with its own noise
def exchange(r0, rng): return None

def challenges(r, guess, rng):
    z = np.zeros(1); out = []; xw = r["xw"]; g = float(np.ravel(guess)[0]); t = (np.arange(L) - C) / FS
    for kind, s in (("faster", 1), ("slower", -1)):
        d = s * rng.uniform(3, 5); d = d if LO + .3 < g + d < HI - .3 else s * .8
        out.append((kind, _speed(r, 2 ** (d / 12)), 1., np.array([d])))
    f = lambda h: _pack(r, np.convolve(xw, h, "same"), np.convolve(r["n"], h, "same"))
    out.append(("no low partials", f(firwin(401, 300 / 8000., pass_zero=False)), 1., z))
    out.append(("dull colour", f(firwin(201, 900 / 8000.)), 1., z))
    out.append(("backwards and upside down", _pack(r, -xw[::-1], -r["n"][::-1]), 1., z))
    out.append(("loudness ramp", _pack(r, xw * 10 ** (rng.choice([-1, 1]) * np.clip(t, -.06, .06) * 120 / 20)), 1., z))
    n = np.tile(np.concatenate([r["n"], r["n"][::-1]]), 2); out.append(("background doubled", _pack(r, xw + n), 1., z))
    return out
