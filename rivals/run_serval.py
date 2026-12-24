"""SERVAL, the public radial-velocity program for HARPS (Zechmeister et al. 2018, MIT licence), with the authors' code, unchanged, on the pairs of short spectra of the test recordings. Reads no reference.

   apt-get install -y gnuplot-nox gcc gfortran
   mkdir serval_home && cd serval_home && git clone https://github.com/mzechmeister/serval && git clone https://github.com/mzechmeister/python && cd serval/src
   gcc -O2 -ansi -fPIC -shared -o polyregression.so polyregression.c -lm ; gcc -O2 -ansi -fPIC -shared -o cbspline.so cbspline.c -lm ; python -m numpy.f2py -c -m spl_int spl_int.f ; cd ../../..
   pip install numpy scipy astropy barycorrpy
   python run_serval.py serval_home [--workers 8]

 Its own fit (fitspec: shifted spline template times a polynomial, kappa-sigma clipping) gets the first night as template, as in its first pass. SERVAL expects the known Earth velocity as starting point; here it has to come from
 the spectra, so a coarse scan with the same fit finds the neighbourhood first. 28 settings are run; the best is picked afterwards WITH the reference, which favours SERVAL. Everything SERVAL prints stays on the screen."""
import argparse, itertools, os, sys, time, numpy as np
from concurrent.futures import ProcessPoolExecutor
ap = argparse.ArgumentParser(); ap.add_argument("home"); ap.add_argument("--workers", type=int, default=8); A = ap.parse_args(); HOME = os.path.abspath(A.home); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HOME, "serval", "src"), os.path.join(HOME, "python")]
N, STEP, C = 1024, .8, 299792.4580                           # pixels, km/s per pixel (constant in log wavelength), km/s
SETTINGS = [(k, n, d, t, m, "photon") for (k, n), d, (t, m) in itertools.product(((3., 2), (2.5, 2), (5., 2), (None, 0)), (3, 1, 5), ((.99, 0), (.97, 2)))] + [(3., 2, 3, 0., 0, "photon"), (3., 2, 3, .99, 0, "flat"), (3., 2, 3, .97, 2, "flat"), (3., 5, 3, .99, 0, "photon")]   # kapsig, nclip, deg, threshold and margin of the mask for the Earth's lines, weights; the first one is SERVAL's default


def fit(a, b, t, s):
    import serval as S; from scipy import interpolate
    kap, ncl, deg, thr, mar, wei = s; w = np.arange(N) * STEP / C; tck = interpolate.splrep(w, a, s=0); tpl = lambda x: interpolate.splev(x, tck); good = np.convolve(t < thr, np.ones(2 * mar + 1), "same") < .5 if thr else np.ones(N, bool); e = np.sqrt(np.maximum(b, .02)) if wei == "photon" else np.ones(N); bad = interpolate.interp1d(w, 1. * ~good, bounds_error=False, fill_value=1.); i = np.arange(N)
    S.debug, S.v_step, S.v_lo, S.v_hi = 0, 1., -64., 65.; k = np.flatnonzero(good & (i >= 82) & (i < N - 82)); k = k if len(k) > 60 else np.arange(82, N - 82); v0 = float(S.fitspec(tpl, w, b, e, v=0., clip=None, keep=k, deg=deg, plot=0)[0].params[0])
    S.v_step, S.v_lo, S.v_hi = .1, -5.5, 5.6; x = i - v0 / STEP; ok = good & (x > 8) & (x < N - 9) & (bad(w - v0 / C) < .01); ok = ok if ok.sum() > 60 else (x > 8) & (x < N - 9); v = float(S.fitspec(tpl, w, b, e, v=v0, clip=kap, nclip=ncl, keep=np.flatnonzero(ok), deg=deg, plot=0)[0].params[0]); return 1e3 * C * np.log1p(v / C)


def go(a):
    s, A3 = a; out = []
    for q in A3:
        try: out.append(fit(*(x.astype(float) for x in q), SETTINGS[s]))
        except Exception as e: print("window failed:", repr(e)[:200], flush=True); out.append(np.nan)
    return out


if __name__ == "__main__":
    Z = np.load(os.path.join(HERE, "star_pairs.npz")); P = Z["P"]; r = np.random.default_rng(0)          # P: pairs x (A, B, T) x 1024 pixels
    from scipy.ndimage import shift; q = P[:5, 0].astype(float); d = r.uniform(-40, 40, 5); err = [fit(a, shift(a, x, order=3, mode="nearest"), np.ones(N), SETTINGS[0]) - x * 800. for a, x in zip(q, d)]; print("self-check with known shifts, errors in m/s:", np.round(err, 1)); assert np.max(np.abs(err)) < 30, "the wrapper does not recover a known shift"
    t = time.time(); I = np.array_split(np.arange(len(P)), 4 * A.workers); V = []
    with ProcessPoolExecutor(A.workers) as ex:
        for s in range(len(SETTINGS)): V.append(np.concatenate(list(ex.map(go, [(s, P[i]) for i in I])))); print(SETTINGS[s], f"done after {time.time() - t:.0f} s, failed {int(np.isnan(V[-1]).sum())}", flush=True); np.savez_compressed(os.path.join(HERE, "serval_answers.npz"), V=np.array(V), settings=[str(x) for x in SETTINGS[:len(V)]], key=Z["key"])
    print("saved serval_answers.npz")
