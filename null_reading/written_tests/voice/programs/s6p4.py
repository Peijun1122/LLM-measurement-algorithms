import numpy as np


def estimate(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    N = x.size
    fs = 16000.0
    if N < 512:
        return 100.0

    x = x - np.mean(x)

    # Band-pass the whole block, then analyse only its centre so that the
    # filter's edge ringing cannot enter the subspace estimate.
    X = np.fft.rfft(x)
    fr = np.fft.rfftfreq(N, 1.0 / fs)
    mask = ((fr >= 80.0) & (fr <= 2800.0)).astype(np.float64)
    k = 5
    mask = np.convolve(mask, np.ones(k) / k, mode="same")
    xf = np.fft.irfft(X * mask, N)

    M = 1024
    start = max(0, (N - M) // 2)
    seg = xf[start:start + M]
    seg = seg - np.mean(seg)
    if np.max(np.abs(seg)) < 1e-12:
        return 100.0

    # Hankel data matrix -> signal subspace (SVD).
    L = 256
    cols = M - L + 1
    idx = np.arange(L)[:, None] + np.arange(cols)[None, :]
    H = seg[idx]
    U, S, _ = np.linalg.svd(H, full_matrices=False)

    K = int(np.sum(S > 0.08 * S[0]))
    K = max(2, min(K, 14))

    # ESPRIT: shift-invariance of the signal subspace gives sinusoid angles.
    Us = U[:, :K]
    Phi = np.linalg.lstsq(Us[:-1, :], Us[1:, :], rcond=None)[0]
    z = np.linalg.eigvals(Phi)
    fr_e = np.abs(np.angle(z)) * fs / (2.0 * np.pi)
    fr_e = fr_e[(fr_e > 80.0) & (fr_e < 2800.0)]
    if fr_e.size == 0:
        return 100.0

    fr_e = np.sort(fr_e)
    merged = [fr_e[0]]
    for f in fr_e[1:]:
        if f - merged[-1] > 0.03 * max(f, 1.0):
            merged.append(f)
    freqs = np.array(merged[:12], dtype=np.float64)

    # Least-squares sinusoid fit: amplitudes tell which components are real.
    t = np.arange(M, dtype=np.float64)
    colsA = []
    for f in freqs:
        w = 2.0 * np.pi * f / fs
        colsA.append(np.cos(w * t))
        colsA.append(np.sin(w * t))
    A = np.stack(colsA, axis=1)
    coef, *_ = np.linalg.lstsq(A, seg, rcond=None)
    amp = np.hypot(coef[0::2], coef[1::2])

    if amp.size == 0 or amp.max() <= 0:
        return 100.0
    good = amp > 0.05 * amp.max()
    freqs = freqs[good]
    amp = amp[good]
    if freqs.size > 8:
        order = np.argsort(amp)[-8:]
        freqs = freqs[order]
        amp = amp[order]
    wts = amp / np.sum(amp)

    # Score candidate fundamentals by log-frequency match to integer multiples.
    cand = np.arange(65.0, 400.0 + 0.25, 0.25)
    sigma = 0.05  # ~0.9 semitone, in log-frequency
    F = freqs[None, :]
    Cn = cand[:, None]
    h = np.maximum(np.round(F / Cn), 1.0)
    mismatch = np.log(F / (h * Cn))
    ker = np.exp(-0.5 * (mismatch / sigma) ** 2)
    score = np.sum(wts[None, :] * ker * (h ** -0.35), axis=1)

    # Extra reward for a real component at f0 itself: kills subharmonics.
    score += 0.25 * np.sum(
        wts[None, :] * np.exp(-0.5 * (np.log(F / Cn) / (2.0 * sigma)) ** 2), axis=1
    )

    j = int(np.argmax(score))
    f0 = float(cand[j])

    # Weighted least-squares refinement with the assigned harmonic numbers.
    hs = np.maximum(np.round(freqs / f0), 1.0)
    den = np.sum(wts * hs * hs)
    if den > 0:
        f0 = float(np.sum(wts * hs * freqs) / den)

    if not np.isfinite(f0) or f0 <= 0:
        f0 = float(cand[j])
    return float(np.clip(f0, 65.0, 400.0))
