import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import percentile_filter, gaussian_filter1d, median_filter

STEP = 800.0
LS = np.arange(-88, 89)


def mad(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return 1e-6
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m)) + 1e-9)


def flat(S, w=201):
    c = gaussian_filter1d(percentile_filter(S, 95, w, mode="nearest"),
                          w / 3.0, mode="nearest")
    return S / np.maximum(c, 1e-9)


def cover(S, T):
    g = np.convolve(T < 0.995, np.ones(5), "same") == 0
    if g.mean() > 0.35:
        return np.interp(np.arange(len(S)), np.flatnonzero(g), S[g])
    return S


def corr_curve(a, b):
    n = len(a)
    N = 2 * n
    cc = np.fft.irfft(np.conj(np.fft.rfft(a, N)) * np.fft.rfft(b, N), N)
    ea = np.r_[0.0, np.cumsum(a * a)]
    eb = np.r_[0.0, np.cumsum(b * b)]
    out = np.full(len(LS), -2.0)
    for j, L0 in enumerate(LS):
        L = int(L0)
        if L >= 0:
            va = ea[n - L] - ea[0]
            vb = eb[n] - eb[L]
            val = cc[L]
        else:
            k = -L
            va = ea[n] - ea[k]
            vb = eb[n - k] - eb[0]
            val = cc[N - k]
        den = np.sqrt(max(va, 0.0) * max(vb, 0.0))
        if den > 1e-12:
            out[j] = val / den
    return out


def top_peaks(c, k=3, sep=2.5):
    c = np.nan_to_num(np.asarray(c, float), nan=-2.0)
    loc = [i for i in range(1, len(c) - 1)
           if c[i] >= c[i - 1] and c[i] > c[i + 1]]
    if not loc:
        loc = [int(np.argmax(c))]
    loc = sorted(set(loc), key=lambda i: -c[i])
    out = []
    for i in loc:
        den = c[i - 1] - 2.0 * c[i] + c[i + 1]
        sh = 0.5 * (c[i - 1] - c[i + 1]) / den if den < -1e-14 else 0.0
        sh = float(np.clip(sh, -0.6, 0.6))
        v = float(LS[i]) + sh
        if all(abs(v - q) >= sep for q in out):
            out.append(v)
        if len(out) >= k:
            break
    return out


def line_peaks(sig):
    sm = gaussian_filter1d(np.maximum(sig, 0.0), 0.8, mode="nearest")
    thr = max(2.6 * mad(sm), 0.012)
    idx = [i for i in range(2, len(sm) - 2)
           if sm[i] > sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > thr]
    idx.sort(key=lambda i: -sm[i])
    pos, dep = [], []
    for i in idx:
        if any(abs(i - p) < 2.0 for p in pos):
            continue
        den = sm[i - 1] - 2.0 * sm[i] + sm[i + 1]
        sh = 0.5 * (sm[i - 1] - sm[i + 1]) / den if den < -1e-12 else 0.0
        sh = float(np.clip(sh, -0.6, 0.6))
        pos.append(i + sh)
        dep.append(max(float(sm[i]), 1e-6))
        if len(pos) >= 16:
            break
    return np.asarray(pos), np.asarray(dep)


def estimate(A, B, T):
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    T = np.asarray(T, float)
    n = len(A)
    if n < 128:
        return 0.0

    Tc = np.clip(np.nan_to_num(T, nan=1.0), 0.01, 1.0)
    Ac = cover(np.maximum(np.nan_to_num(A, nan=0.01), 0.008), Tc)
    Bc = cover(np.maximum(np.nan_to_num(B, nan=0.01), 0.008), Tc)

    x = np.arange(n, dtype=float)
    X = np.polynomial.chebyshev.chebvander(2.0 * x / (n - 1.0) - 1.0, 3)
    spl = CubicSpline(x, Ac)
    dspl = spl.derivative()

    def solve(Btarget, v0, it=7, clip=4.0):
        v = float(np.clip(v0, -88.0, 88.0))
        rob = np.ones(n, bool)
        P = np.ones(n)
        Tval = np.ones(n)
        valid = np.ones(n, bool)

        for k in range(it):
            pos = x - v
            pc = np.clip(pos, 0.0, n - 1.0)
            valid = (pos >= 2.0) & (pos <= n - 3.0)
            ok = valid & rob
            if ok.sum() < 80:
                ok = valid & rob
            if ok.sum() < 50:
                ok = valid
                rob = np.ones(n, bool)
            Tval = spl(pc)
            D = -dspl(pc)
            w0 = 1.0 / np.maximum(Btarget + np.abs(Tval), 0.05)
            w = np.sqrt(np.maximum(w0 * ok, 0.0))

            M = (X * Tval[:, None]) * w[:, None]
            c = np.linalg.lstsq(M, Btarget * w, rcond=None)[0]
            P = X @ c
            y = Btarget * w
            J = np.c_[X * Tval[:, None], P * D] * w[:, None]
            r = (y - (P * Tval) * w)
            try:
                sol = np.linalg.lstsq(J, r, rcond=None)[0]
                dv = float(np.clip(sol[-1], -2.0, 2.0))
            except Exception:
                dv = 0.0

            v = float(np.clip(v + dv, -88.0, 88.0))
            if k >= 2:
                pos2 = x - v
                pc2 = np.clip(pos2, 0.0, n - 1.0)
                valid2 = (pos2 >= 2.0) & (pos2 <= n - 3.0)
                T2 = spl(pc2)
                rr = (Btarget - P * Tval) / np.sqrt(
                    np.maximum(Btarget + np.abs(T2), 0.05))
                sel = valid2 & rob
                if sel.sum() < 30:
                    sel = valid2
                sg = mad(rr[sel]) if sel.sum() else 1.0
                newrob = np.abs(rr) < clip * sg
                if (valid2 & newrob).sum() >= 100:
                    rob = newrob
            if abs(dv) < 2e-5 and k >= 4:
                break

        pos = x - v
        pc = np.clip(pos, 0.0, n - 1.0)
        valid = (pos >= 2.0) & (pos <= n - 3.0)
        ok = valid & rob
        if ok.sum() < 50:
            ok = valid
        Tval = spl(pc)
        w0 = 1.0 / np.maximum(Btarget + np.abs(Tval), 0.05)
        w = np.sqrt(np.maximum(w0 * ok, 0.0))
        c = np.linalg.lstsq((X * Tval[:, None]) * w[:, None],
                            Btarget * w, rcond=None)[0]
        P = X @ c
        resid = Btarget - P * Tval
        return {
            "v": float(v), "resid": resid, "valid": valid,
            "T": Tval, "P": P, "B": Btarget.copy()
        }

    # Candidate search in the continuum-flattened spectra.
    fa = 1.0 - flat(Ac)
    fb = 1.0 - flat(Bc)

    a0 = fa - fa.mean()
    b0 = fb - fb.mean()
    c0 = corr_curve(a0, b0)
    candidates = top_peaks(c0, k=3, sep=2.5)

    qa = float(np.percentile(np.maximum(fa, 0.0), 98)) + 1e-6
    qb = float(np.percentile(np.maximum(fb, 0.0), 98)) + 1e-6
    pa = np.clip(np.maximum(fa, 0.0), 0.0, qa)
    pb = np.clip(np.maximum(fb, 0.0), 0.0, qb)
    pa0 = pa - pa.mean()
    pb0 = pb - pb.mean()
    c1 = corr_curve(pa0, pb0)
    candidates.extend(top_peaks(c1, k=2, sep=2.5))

    ga = np.gradient(pa)
    gb = np.gradient(pb)
    sga = max(mad(ga), 1e-5)
    sgb = max(mad(gb), 1e-5)
    ga = np.clip(ga, -4.0 * sga, 4.0 * sga)
    gb = np.clip(gb, -4.0 * sgb, 4.0 * sgb)
    c2 = corr_curve(ga - ga.mean(), gb - gb.mean())
    candidates.extend(top_peaks(c2, k=1, sep=2.5))

    lpa, dpa = line_peaks(pa)
    lpb, dpb = line_peaks(pb)
    if len(lpa) and len(lpb):
        votes = np.zeros(len(LS), float)
        for i in range(len(lpa)):
            for j in range(len(lpb)):
                lag = lpb[j] - lpa[i]
                if -88.0 <= lag <= 88.0:
                    kk = int(round(lag)) + 88
                    if 0 <= kk < len(votes):
                        votes[kk] += min(dpa[i], dpb[j])
        votes = np.convolve(votes, np.array([0.25, 0.5, 0.25]), mode="same")
        candidates.extend(top_peaks(votes, k=2, sep=2.5))

    candidates.append(0.0)
    cand = []
    for v in candidates:
        if not np.isfinite(v) or v < -88.0 or v > 88.0:
            continue
        if all(abs(v - q) >= 2.2 for q in cand):
            cand.append(float(v))
    if not cand:
        cand = [0.0]
    cand = cand[:6]

    coarse = [solve(Bc, v0, it=7) for v0 in cand]

    def score_one(fit, common):
        valid = fit["valid"]
        if valid.sum() < 80:
            return 1e9
        Bw = fit["B"]
        Tv = fit["T"]
        sw = 1.0 / np.maximum(Bw + np.abs(Tv), 0.05)
        z = fit["resid"] * np.sqrt(np.maximum(sw, 0.0))
        zz = np.abs(z) / max(common, 1e-7)
        delta = 3.2
        rho = np.where(zz <= delta, 0.5 * zz * zz,
                       delta * (zz - 0.5 * delta))
        sc = float(rho[valid].mean())
        sc += 0.02 * (1.0 - float(valid.mean()))
        return sc

    scales = []
    for f in coarse:
        v = f["valid"]
        sw = 1.0 / np.maximum(f["B"] + np.abs(f["T"]), 0.05)
        z = f["resid"] * np.sqrt(np.maximum(sw, 0.0))
        scales.append(max(mad(z[v]) if v.sum() > 30 else 1.0, 1e-6))
    common = max(float(np.min(scales)), 1e-6)

    scores = [score_one(f, common) for f in coarse]
    order = np.argsort(scores)[:2]

    # Remove residual smooth/step continuum mismatch only for the best few.
    def adaptive(fit):
        v = fit["v"]
        qacc = np.zeros(n)
        Bwork = Bc.copy()
        for stage in range(2):
            f = solve(Bwork, v, it=6)
            v = f["v"]
            valid = f["valid"]
            if valid.sum() < 100:
                break
            pred = np.maximum(f["P"] * f["T"], 0.01)
            rlog = np.log(np.maximum(Bwork, 0.01)) - np.log(pred)
            rlog = np.clip(rlog, -2.0, 2.0)
            rf = np.interp(x, x[valid], rlog[valid])
            qnew = median_filter(rf, size=41, mode="nearest")
            qnew = gaussian_filter1d(qnew, 1.5, mode="nearest")
            qnew = np.clip(qnew, -0.35, 0.35)
            qacc = np.clip(qacc + qnew, -0.80, 0.80)
            Bwork = Bc * np.exp(-qacc)
        return solve(Bwork, v, it=7)

    finals = [adaptive(coarse[i]) for i in order]
    fscales = []
    for f in finals:
        vv = f["valid"]
        sw = 1.0 / np.maximum(f["B"] + np.abs(f["T"]), 0.05)
        z = f["resid"] * np.sqrt(np.maximum(sw, 0.0))
        fscales.append(max(mad(z[vv]) if vv.sum() > 30 else 1.0, 1e-6))
    fcommon = max(float(np.min(fscales)), 1e-6)
    fscores = [score_one(f, fcommon) for f in finals]
    best = finals[int(np.argmin(fscores))]

    return float(np.clip(best["v"], -90.0, 90.0) * STEP)
