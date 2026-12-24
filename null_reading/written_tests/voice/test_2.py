# verifier.py
"""Error test for fundamental-frequency (pitch) programs.

Pitch has no balanced state: octave errors, echo following and response to
background do not disappear when the pitch is scaled.  We therefore use
substituted real material: a real pitch-sized block of the recording repeated
with integer period P (fundamental = 16000/P exactly), mixed with real
background from n, plus a moderate known pitch scaling for the bracket.
"""
import numpy as np

FS = 16000.0
C = 3200
XOFF = 2400
XLEN = 1600
CAP = 12.0
M = 1


def _copy(r):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in r.items()}


def _with_xw(r, xw):
    o = _copy(r)
    xw = np.asarray(xw, float)
    o["xw"] = xw
    o["x"] = xw[XOFF:XOFF + XLEN].copy()
    return o


def _with_x(r, x):
    o = _copy(r)
    xw = o["xw"].copy()
    xw[XOFF:XOFF + XLEN] = np.asarray(x, float)
    o["xw"] = xw
    o["x"] = xw[XOFF:XOFF + XLEN].copy()
    return o


def _interp(arr, pos, half=8):
    """Windowed-sinc interpolation; the same interpolation is used everywhere,
       so plain and changed recordings carry identical traces."""
    a = np.asarray(arr, float)
    n = a.size
    pos = np.clip(np.asarray(pos, float), 0.0, n - 1.0)
    i0 = np.floor(pos).astype(np.int64)
    f = pos - i0
    k = np.arange(-half + 1, half + 1, dtype=float)
    idx = np.clip(i0[:, None] + k[None, :].astype(np.int64), 0, n - 1)
    vals = a[idx]
    u = f[:, None] - k[None, :]
    w = np.sinc(u) * (0.5 * (1.0 + np.cos(np.pi * np.clip(u / half, -1.0, 1.0))))
    sw = np.sum(w, axis=1, keepdims=True)
    w = w / np.where(np.abs(sw) > 1e-15, sw, 1.0)
    return np.sum(vals * w, axis=1)


def _resample_array(arr, alpha, center=C):
    n = np.arange(np.size(arr), dtype=float)
    return _interp(arr, center + alpha * (n - center))


def _pitch_scale(r, alpha):
    """Play xw faster by alpha about C: the pitch is multiplied by alpha.
       For a band-limited signal 8-tap windowed sinc is accurate to <0.01 semitone."""
    return _with_xw(r, _resample_array(np.asarray(r["xw"], float), alpha, C))


def _smooth_warp(r, a, cycles):
    """Low-frequency time warp that fixes C and has unit slope at C: the
       instantaneous pitch at the middle is unchanged while the samples carry
       ordinary fractional-sample interpolation."""
    xw = np.asarray(r["xw"], float)
    nw = xw.size
    n = np.arange(nw, dtype=float) - C
    beta = 2.0 * np.pi * float(cycles) / float(nw)
    src = C + n + a * (np.cos(beta * n) - 1.0)
    return _with_xw(r, _interp(xw, src))


def prepare(r, rng):
    o = _copy(r)
    for _ in range(2):
        a = float(rng.uniform(0.4, 1.4))
        cyc = int(rng.integers(1, 4))
        o = _smooth_warp(o, a, cyc)
    return o


def _choose_d(g, rng, lo, hi):
    if not np.isfinite(g):
        g = 12.0
    toward = -1.0 if g > 12.0 else 1.0
    for _ in range(8):
        sign = toward if rng.random() < 0.60 else -toward
        d = sign * float(rng.uniform(lo, hi))
        if -6.5 <= g + d <= 23.2:
            return float(d)
    d = float(np.clip(12.0 - g, -hi, hi))
    if abs(d) < lo:
        d = lo if g < 12.0 else -lo
    return float(d)


def balance(r, guess, rng):
    """No balanced state: one moderate known pitch scaling instead."""
    g = float(np.asarray(guess, float).reshape(-1)[0])
    d = _choose_d(g, rng, 2.0, 4.0)
    return _pitch_scale(r, 2.0 ** (d / 12.0)), 1.0, np.array([d], float)


def halves(r0, rng):
    # Independent parts cannot both hold the instantaneous pitch at the middle.
    return None


def exchange(r0, rng):
    # No balanced state exists, hence no exchange at balance.
    return None


def _background_wave(n, length, rng):
    n = np.asarray(n, float)
    if n.size == 0:
        return np.zeros(length)
    nn = n[::-1].copy() if rng.random() < 0.5 else n.copy()
    idx = (np.arange(length) - XOFF) % nn.size
    return nn[idx].copy()


def _crest(y):
    y = np.asarray(y, float)
    y = y - np.mean(y)
    s = float(np.std(y))
    if s <= 0.0:
        return 0.0
    return float(np.max(np.abs(y)) / s)


def _choose_P(g, rng):
    for _ in range(10):
        sgn = 1.0 if rng.random() < 0.5 else -1.0
        target = g + sgn * float(rng.uniform(0.7, 1.7))
        if target < -6.0 or target > 23.5:
            target = g - sgn * float(rng.uniform(0.7, 1.7))
        target = float(np.clip(target, -6.4, 23.2))
        P = int(round(160.0 * 2.0 ** (-target / 12.0)))
        P = int(np.clip(P, 40, 246))
        q = float(12.0 * np.log2((FS / float(P)) / 100.0))
        if abs(q - g) > 0.08:
            return P, q
    P = int(np.clip(round(160.0 * 2.0 ** (-(g + 1.2) / 12.0)), 40, 246))
    return P, float(12.0 * np.log2((FS / float(P)) / 100.0))


def _noise_from_resid(x, g):
    """Difficulty of the recording measured without a right answer:
       residual at the guessed period (echo of the periodic voice does not enter
       this residual; it is periodic at the same period)."""
    P0 = int(np.clip(round(160.0 * 2.0 ** (-g / 12.0)), 40, 246))
    if x.size <= P0 + 16:
        return 0.0
    resid = x[P0:] - x[:-P0]
    return float(np.std(resid) / np.sqrt(2.0))


def substitute(r, guess, rng):
    """Replace the voice by a real pitch-sized block repeated with period P.
       The resulting periodic voice has fundamental 16000/P exactly; its
       strength, noise and peak ratio are matched to the recording."""
    g = float(np.asarray(guess, float).reshape(-1)[0])
    if not np.isfinite(g):
        g = 12.0
    P, qP = _choose_P(g, rng)

    xw = np.asarray(r["xw"], float)
    x = np.asarray(r["x"], float)
    n = np.asarray(r["n"], float)
    N = xw.size

    hi = min(XOFF + XLEN - P, N - P - 2)
    lo = XOFF
    if hi >= lo:
        cand = np.arange(lo, hi + 1)
    else:
        s = min(max(C - P // 2, 0), max(N - P - 2, 0))
        cand = np.array([s])
    d0 = np.abs(xw[cand] - xw[cand + P])
    d1 = np.abs((xw[cand + 1] - xw[cand]) - (xw[cand + P + 1] - xw[cand + P]))
    cost = d0 + 0.5 * d1
    order = np.argsort(cost)[:5]
    start = int(cand[order[int(rng.integers(0, order.size))]])
    Braw = xw[start:start + P].copy()
    Braw -= np.mean(Braw)
    bs = float(np.std(Braw))
    if bs <= 0.0:
        Braw = np.zeros(P, float)
        Braw[0] = 1.0
        bs = 1.0
    Braw /= bs

    # tiny real noise piece to break accidental sub-periods (real n samples)
    if n.size >= 8:
        k = max(4, min(16, P // 6))
        if k < P and n.size >= k:
            j = int(rng.integers(0, n.size - k + 1))
            piece = n[j:j + k] - np.mean(n[j:j + k])
            ps = float(np.std(piece))
            if ps > 0.0:
                piece = piece * (2.0e-4 / ps)
                at = int(rng.integers(0, P - k + 1))
                Braw[at:at + k] += piece
                bs = float(np.std(Braw))
                if bs > 0.0:
                    Braw /= bs

    # strength / noise / peak-ratio matching (numbers needing no right answer)
    xr = float(np.std(x))
    if not np.isfinite(xr) or xr <= 0.0:
        xr = 1.0
    nr = float(np.std(n)) if n.size else 0.0
    resid_noise = _noise_from_resid(x - np.mean(x), g)
    target_total = float(min(max(nr, resid_noise), 0.80 * xr))
    eg = float(rng.uniform(0.10, 0.35)) if rng.random() < 0.5 else 0.0
    nt = float(np.sqrt(max(target_total ** 2 - (eg * xr) ** 2, 0.0)))
    nt = float(min(nt, 0.85 * xr))
    vt = float(np.sqrt(max(xr ** 2 - nt ** 2, 0.1 * xr ** 2)))
    xcrest = _crest(x)

    nbg = _background_wave(n, N, rng)
    ns = float(np.std(nbg))
    if ns > 0.0 and nt > 0.0:
        nbg = nbg * (nt / ns)
    else:
        nbg = np.zeros(N, float)

    if eg > 0.0:
        D = int(rng.integers(90, 651))
        if abs(D % P) < 6 or abs(D % P - P) < 6:
            D = int(min(max(D + 40, 90), 650))
    else:
        D = 0

    phase = int(rng.integers(0, P))
    idx_period = (np.arange(N) + phase) % P
    phi = float(rng.uniform(0.0, 2.0 * np.pi))
    best, best_cost = None, np.inf
    for m in (0.15, 0.30, 0.45, 0.60, 0.75):
        env = 1.0 + m * np.cos(2.0 * np.pi * np.arange(P) / float(P) + phi)
        B = Braw * env
        B -= np.mean(B)
        bstd = float(np.std(B))
        if bstd <= 1e-12:
            B = Braw.copy()
            bstd = 1e-12
        B /= bstd
        voice = B[idx_period].copy()
        if eg > 0.0:
            v2 = voice.copy()
            v2[D:] += eg * voice[:-D]
            ve = float(np.std(v2))
            if ve > 0.0:
                voice = v2 * (vt / ve)
        else:
            voice = voice * vt
        y = voice + nbg
        sy = float(np.std(y))
        if sy > 0.0:
            y *= xr / sy
        cc = abs(_crest(y) - xcrest)
        if cc < best_cost:
            best_cost = cc
            best = y
    y = best
    sy = float(np.std(y))
    if sy > 0.0:
        y *= xr / sy
    return _with_xw(r, y), np.array([qP], float)


def challenges(r, guess, rng):
    x = np.asarray(r["x"], float)
    xw = np.asarray(r["xw"], float)
    n = np.asarray(r["n"], float)
    N = xw.size
    z = np.array([0.0], float)
    g = float(np.asarray(guess, float).reshape(-1)[0])
    if not np.isfinite(g):
        g = 12.0
    xr = float(np.std(x))
    if not np.isfinite(xr) or xr <= 0.0:
        xr = 1.0
    out = []

    # 1. polarity: sign reversed, pitch unchanged.
    out.append(("polarity", _with_xw(r, -xw), 1.0, z))

    # 2. time reversal about the exact middle sample (extra xw sample on the left).
    rev = xw[4000 - np.arange(XLEN)]
    out.append(("time_reverse", _with_x(r, rev), 1.0, z))

    # 3. level change.
    gain = float(rng.uniform(0.55, 1.70))
    out.append(("level", _with_xw(r, gain * xw), 1.0, z))

    # 4. real background from the quietest place, moved and scaled.
    nr = float(np.std(n)) if n.size else 0.0
    if nr > 0.0:
        lev = float(rng.uniform(0.20, 0.40)) * xr / nr
        bg = _background_wave(n, N, rng) * lev
        out.append(("background", _with_xw(r, xw + bg), 1.0, z))
    else:
        out.append(("background", _with_xw(r, xw.copy()), 1.0, z))

    # 5. real echo of an earlier part of the same recording.
    D = int(rng.integers(90, 651))
    eg = float(rng.uniform(0.30, 0.50))
    y = xw.copy()
    y[D:] += eg * xw[:-D]
    out.append(("echo", _with_xw(r, y), 1.0, z))

    # 6. uneven amplitude across the frame: phase/frequency unchanged.
    k = float(rng.uniform(0.8, 2.0)) * (1.0 if rng.random() < 0.5 else -1.0)
    u = np.linspace(0.0, 1.0, N)
    env = np.exp(k * (u - 0.5))
    out.append(("uneven", _with_xw(r, xw * env), 1.0, z))

    # 7. another real voiced portion mixed in (follow-the-wrong-object trap).
    shift = int(rng.integers(1200, 2201))
    if rng.random() < 0.5:
        other = np.zeros(N, float)
        other[shift:] = xw[:-shift]
    else:
        other = np.zeros(N, float)
        other[:-shift] = xw[shift:]
    d3 = 3.0 if rng.random() < 0.6 else 12.0
    if rng.random() < 0.5:
        d3 = -d3
    other = _resample_array(other, 2.0 ** (d3 / 12.0))
    oseg = other[XOFF:XOFF + XLEN]
    orms = float(np.std(oseg))
    if orms > 0.0 and xr > 0.0:
        og = float(rng.uniform(0.28, 0.48)) * xr / orms
        out.append(("other_voice", _with_xw(r, xw + og * other), 1.0, z))
    else:
        out.append(("other_voice", _with_xw(r, xw.copy()), 1.0, z))

    # 8. another moderate known pitch scaling.
    d2 = _choose_d(g, rng, 2.5, 5.0)
    out.append(("pitch_change", _pitch_scale(r, 2.0 ** (d2 / 12.0)),
                1.0, np.array([d2], float)))

    return out
