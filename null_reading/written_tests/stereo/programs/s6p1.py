import numpy as np

def estimate(L, R):
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)

    scores = np.zeros(61, dtype=np.float64)
    scales = [(25, 0.72), (41, 0.28)]

    for n, scale_weight in scales:
        r = n // 2
        y0 = 32 - r
        x0 = 32 - r

        u = np.arange(n, dtype=np.float64) - r
        spatial_sigma = n / 4.0
        g = np.exp(-(u[:, None] ** 2 + u[None, :] ** 2) /
                   (2.0 * spatial_sigma * spatial_sigma))

        fy = np.fft.fftfreq(n)[:, None]
        fx = np.fft.fftfreq(n)[None, :]
        freq_weight = np.exp(-(fy * fy + fx * fx) / (2.0 * 0.20 * 0.20))
        freq_weight[0, 0] = 0.0

        a = L[y0:y0 + n, x0:x0 + n].copy()
        a -= a.mean()
        a *= g
        FA = np.fft.fft2(a)
        magA = np.abs(FA)

        local_scores = np.empty(61, dtype=np.float64)

        for d in range(61):
            c0 = 64 - d + x0
            b = R[y0:y0 + n, c0:c0 + n].copy()
            b -= b.mean()
            b *= g
            FB = np.fft.fft2(b)
            magB = np.abs(FB)

            cross_real = (np.conj(FA) * FB).real
            prod_mag = magA * magB
            cos_phase = cross_real / (prod_mag + 1e-6)

            # Partially whitened phase coherence: less sensitive to brightness,
            # but not dominated by pure-noise high frequencies.
            weight = freq_weight * (prod_mag + 1e-6) ** 0.35
            denom = np.sum(weight)
            if denom > 1e-12:
                local_scores[d] = np.sum(weight * cos_phase) / denom
            else:
                local_scores[d] = 0.0

        scores += scale_weight * local_scores

    idx = int(np.argmax(scores))
    peak = float(idx)

    if 0 < idx < 60:
        s0 = scores[idx - 1]
        s1 = scores[idx]
        s2 = scores[idx + 1]
        denom = s0 - 2.0 * s1 + s2
        if abs(denom) > 1e-10:
            delta = 0.5 * (s0 - s2) / denom
            if abs(delta) <= 0.75:
                peak = float(idx) + delta

    return peak
