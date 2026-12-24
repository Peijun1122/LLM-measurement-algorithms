"""Crowded star fields: ground-based images (Pan-STARRS1) and Hubble catalogues of the same globular clusters.

Keep `clusters/<name>/ps1_i.fits`, a cutout of the i-band stack (ps1images.stsci.edu), and `clusters/<name>/hst.txt`, the
catalogue of the ACS Survey of Galactic Globular Clusters (archive.stsci.edu/prepds/acsggct). The question is how much
light comes from the star at the centre of a 48 x 48 pixel stamp.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, minimum_filter
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from . import folder
from .harps import header

DEVELOPMENT = ("ngc5466", "ngc6205", "ngc5272")
TEST = ("ngc5053", "ngc4147", "ngc6218", "ngc6254", "ngc6341", "ngc5904", "ngc5024", "ngc6171")
HALF = 32                                       # half a stamp with its rim of 8 pixels
RADIUS = 0.4                                    # arcseconds that count as the centre
NO_DATA = -1e6
SKY_LIMIT = 480                                 # a star is detected when its smoothed peak is this far above the sky
# Light within 10 pixels of a star of I = 20 and V - I = 0.8, in units of the zero point of the survey, and its change per
# magnitude of V - I. Measured on isolated stars of the development clusters, then fixed for all clusters.
ZERO_POINT, COLOUR = 0.565, -0.10
yy25, xx25 = np.mgrid[-12:13, -12:13]
yy64, xx64 = np.mgrid[-HALF:HALF, -HALF:HALF]


def image(cluster):
    data = (folder("clusters") / cluster / "ps1_i.fits").read_bytes()
    h, i = header(data)
    n, m = int(h["NAXIS1"]), int(h["NAXIS2"])
    A = np.frombuffer(data, ">f4", n * m, i).reshape(m, n).astype(float)
    return np.where((A == 0) | np.isnan(A), NO_DATA, A), h


def sky_level(A):
    return np.percentile(A[A > -1e5], 20)


def spread(A):
    """Scatter of the differences of neighbouring pixels in a corner of the image."""
    d = np.diff(A[:300, :300], axis=1)
    d = d[np.abs(d) < 1e5]
    return 1.4826 * np.median(np.abs(d - np.median(d)))


def noise_level(A):
    """Noise per pixel of the empty sky; the factor 1.3 accounts for the correlation between neighbours."""
    return spread(A) / 1.414 * 1.3


def vertex(a, b, c):
    """Position of the maximum of a parabola through three neighbours."""
    curvature = a - 2 * b + c
    return 0.5 * (a - c) / np.where(curvature == 0, 1, curvature)


def peaks(A, level):
    """Local maxima of the slightly smoothed image above `level`: x, y (sub-pixel) and height."""
    G = gaussian_filter(np.maximum(A, -1e4), 1.0)
    m = (G == maximum_filter(G, 5)) & (G > level) & (minimum_filter(A, 2 * HALF + 1) > -1e5)
    edge = HALF + 4
    m[:edge] = m[-edge:] = False
    m[:, :edge] = m[:, -edge:] = False
    y, x = np.nonzero(m)
    return x + vertex(G[y, x - 1], G[y, x], G[y, x + 1]), y + vertex(G[y - 1, x], G[y, x], G[y + 1, x]), G[y, x]


def unit_light(P):
    r = np.hypot(yy25, xx25)
    P = P - np.median(P[r > 10.5])
    return P / P[r < 10].sum()


def donors(A, X, Y, G, n=240, rounds=4):
    """Recorded stars whose shape can be trusted, and the mean profile P (25 x 25 pixels, unit light).

    Their net peak lies between 2 and 15 % of the largest value of the image (brighter stars are flattened by the detector)
    and they have the least light of neighbours around them. Neighbours are fitted with the profile and subtracted. A star is
    kept when its light between 5 and 10 pixels agrees with that of the profile within 2 % of the total. Returns P, the stars
    resampled to their own centre, their raw pixels around the nearest pixel, and their position within that pixel.
    """
    height, top, tree, r = G - sky_level(A), A.max(), cKDTree(np.c_[X, Y]), np.hypot(yy25, xx25)
    candidates = np.flatnonzero((height > 0.02 * top) & (height < 0.15 * top))
    dirt = []
    for i in candidates:
        j = np.array([q for q in tree.query_ball_point((X[i], Y[i]), 16) if q != i], int)
        d = np.hypot(X[j] - X[i], Y[j] - Y[i])
        dirt.append((height[j] * np.exp(-np.maximum(d - 3, 0) / 4)).sum() / height[i] + 9 * np.any(d < 3) + 9 * np.any(height[j] > 3 * height[i]))
    use = candidates[np.argsort(dirt)[:n]]
    neighbours = {i: np.array([q for q in tree.query_ball_point((X[i], Y[i]), 18) if q != i], int) for i in use}

    def cut(x, y):
        return map_coordinates(A, [y + yy25, x + xx25], order=3, mode="nearest")

    def placed(Q, x0, y0, j):
        return np.array([map_coordinates(Q, [yy25 - (Y[q] - y0) + 12, xx25 - (X[q] - x0) + 12], order=3, mode="constant").ravel() for q in j]).reshape(len(j), 625)

    def clean(S, Q, x0, y0, i):
        others = placed(Q, x0, y0, neighbours[i])
        light = np.linalg.lstsq(np.c_[placed(Q, x0, y0, [i]).T, np.ones(625), others.T], S.ravel(), rcond=None)[0]
        return S - (others.T @ np.maximum(light[2:], 0)).reshape(25, 25)

    def inside(P):
        P = np.where(r < 11, np.clip(P, 0, None), 0)
        return P / P.sum()

    P = np.median([unit_light(cut(X[i], Y[i])) for i in use[:25]], 0)
    for _ in range(rounds):
        Q = inside(P)
        C = np.array([unit_light(clean(cut(X[i], Y[i]), Q, X[i], Y[i], i)) for i in use])
        P = np.median(C, 0)
        distance = np.sqrt(((C - P) ** 2).sum((1, 2)))
        P = np.median(C[distance < 3 * np.median(distance)], 0)

    def ring(S):
        return S[..., (r >= 5) & (r < 10)].sum(-1)

    for _ in range(3):
        off = np.abs(ring(C) - ring(P))
        keep = off < max(0.02, np.sort(off)[min(24, len(off) - 1)])
        P = np.median(C[keep], 0)
    P, raw, phase = inside(P), [], []
    for i in use[keep]:
        u, v = int(round(X[i])), int(round(Y[i]))
        S = clean(A[v - 12:v + 13, u - 12:u + 13], P, u, v, i)
        d = np.hypot(yy25 - (Y[i] - v), xx25 - (X[i] - u))
        S = S - np.median(S[d > 10.5])
        raw.append(np.where(d < 11, S / S[d < 10].sum(), 0))
        phase.append((X[i] - u, Y[i] - v))
    return P, np.where(r < 11, C[keep], 0), np.array(raw), np.array(phase)


def windows(cluster, n, seed):
    """Stamps (64 x 64 pixels with rim) of random detected stars, evenly over brightness, and their places. Images only."""
    A, _ = image(cluster)
    s = sky_level(A)
    X, Y, G = peaks(A, s + SKY_LIMIT)
    rng = np.random.default_rng(seed)
    usable = np.flatnonzero((G - s > 900) & (G - s < 0.25 * A.max()))
    L = np.log(G[usable] - s)
    fifth = np.digitize(L, np.percentile(L, [20, 40, 60, 80]))
    pick = np.concatenate([rng.permutation(usable[fifth == k])[:n // 5 + 1] for k in range(5)])
    pick = rng.permutation(pick)[:n]
    stamps = [map_coordinates(A, [Y[i] + yy64, X[i] + xx64], order=3, mode="nearest") for i in pick]
    return stamps, np.c_[X[pick], Y[pick]], donors(A, X, Y, G)[0], noise_level(A)


def surroundings(A, P):
    """Mean light between 2.5 and 8 pixels around every pixel, and the part of a star's own light that falls there."""
    r = np.hypot(*np.mgrid[-8:9, -8:9])
    w = ((r >= 2.5) & (r < 8)).astype(float)
    w /= w.sum()
    return fftconvolve(np.maximum(A, -1e4), w, "same"), float((P[4:21, 4:21] * w).sum())


def laid(cluster, places, seed, light, k=4):
    """The exam: k stamps per star in which a recorded star of known light was laid on an empty place of the same sky.

    The places lie 20 to 110 pixels away, hold no detected star within 1.6 pixels and are as crowded as the surroundings of
    the star itself. The raw pixels of a recorded star are scaled and added without interpolation. The peak is then found
    again and the stamp cut out by the same steps as for every other star. The answer of a program must be `light`.
    """
    A, _ = image(cluster)
    s = sky_level(A)
    X, Y, G = peaks(A, s + SKY_LIMIT)
    P, _, raw, phase = donors(A, X, Y, G)
    tree, rng = cKDTree(np.c_[X, Y]), np.random.default_rng(seed + 555)
    n, m = A.shape
    B = HALF + 10
    around, own = surroundings(A, P)
    soft = 3 * spread(A)
    out = []
    for (x, y), q in zip(places, light):
        target = around[int(round(y)), int(round(x))] - q * own - s
        angle, distance = rng.uniform(0, 2 * np.pi, 1500), np.sqrt(rng.uniform(20.0 ** 2, 110.0 ** 2, 1500))
        u, v = np.round(x + distance * np.cos(angle)).astype(int), np.round(y + distance * np.sin(angle)).astype(int)
        j = rng.integers(0, len(raw), 1500)
        g = (u > B) & (u < m - B) & (v > B) & (v < n - B)
        u, v, j = u[g], v[g], j[g]
        g = tree.query(np.c_[u + phase[j, 0], v + phase[j, 1]])[0] >= 1.6
        u, v, j = u[g], v[g], j[g]
        order = np.argsort(np.abs(np.arcsinh((around[v, u] - s) / soft) - np.arcsinh(target / soft)))
        stamps, used = [], []
        for i in order:
            if len(stamps) == k:
                break
            if any(np.hypot(u[i] - a, v[i] - b) < 4 for a, b in used):
                continue
            W = A[v[i] - B:v[i] + B, u[i] - B:u[i] + B].copy()
            if W.min() < -1e5:
                continue
            W[B - 12:B + 13, B - 12:B + 13] += q * raw[j[i]]
            g = gaussian_filter(np.maximum(W, -1e4), 1.0)
            near = g[B - 2:B + 3, B - 2:B + 3]
            b, e = np.unravel_index(near.argmax(), near.shape)
            b, e = b + B - 2, e + B - 2
            if g[b, e] < g[b - 2:b + 3, e - 2:e + 3].max() or g[b, e] - s < 900:
                continue
            x1, y1 = e + vertex(g[b, e - 1], g[b, e], g[b, e + 1]), b + vertex(g[b - 1, e], g[b, e], g[b + 1, e])
            if np.hypot(x1 - B - phase[j[i], 0], y1 - B - phase[j[i], 1]) > 1.6:
                continue
            stamps.append(map_coordinates(W, [y1 + yy64, x1 + xx64], order=3, mode="nearest"))
            used.append((u[i], v[i]))
        out.append(stamps + [np.full((64, 64), np.nan)] * (k - len(stamps)))
    return np.array(out)


def celestial(h, x, y):
    """Right ascension and declination of image positions (gnomonic projection)."""
    X = np.radians((x + 1 - float(h["CRPIX1"])) * float(h["CDELT1"]) * float(h["PC001001"]))
    Y = np.radians((y + 1 - float(h["CRPIX2"])) * float(h["CDELT2"]) * float(h["PC002002"]))
    a0, d0, r = np.radians(float(h["CRVAL1"])), np.radians(float(h["CRVAL2"])), np.hypot(X, Y)
    t = np.arctan(r)
    s = np.where(r > 0, np.sin(t) / np.maximum(r, 1e-300), 1.0)
    d = np.arcsin(np.cos(t) * np.sin(d0) + Y * s * np.cos(d0))
    return np.degrees(a0 + np.arctan2(X * s, np.cos(d0) * np.cos(t) - Y * s * np.sin(d0))), np.degrees(d)


def hubble(cluster, A, h, X, Y, G):
    """Positions (arcseconds, in the frame of the ground image after an offset) and light of the Hubble stars."""
    C = np.loadtxt(folder("clusters") / cluster / "hst.txt", skiprows=3, usecols=(9, 10, 5, 21, 22))       # V, I, V - I, RA, Dec
    C = C[(C[:, 1] < 90) & (C[:, 0] < 90) & (C[:, 1] > 11)]
    C = C[C[:, 2] < 3]
    ra, dec = celestial(h, X, Y)
    cos = np.cos(np.radians(np.median(C[:, 4])))
    ground, sky = np.c_[ra * cos, dec] * 3600, np.c_[C[:, 3] * cos, C[:, 4]] * 3600
    bright, offset = C[:, 1] < np.percentile(C[:, 1], 8), np.zeros(2)
    for radius in (1.5, 0.5, 0.3, 0.3):
        d, i = cKDTree(sky[bright]).query(ground + offset, distance_upper_bound=radius)
        k = np.isfinite(d) & (G > np.percentile(G, 80))
        offset = offset + np.median(sky[bright][i[k]] - ground[k] - offset, 0)
    light = ZERO_POINT * 100 * float(h["EXPTIME"]) * 10 ** (-0.4 * (C[:, 1] - 20)) * (1 + COLOUR * (C[:, 2] - 0.8))
    return sky, light, cos, offset


def reference(cluster, places, left=0.15):
    """Light of the main Hubble star within 0.4 arcseconds of each place.

    nan when the place lies outside the Hubble field, or when the ground image still shows a star within that radius after the
    main star has been subtracted: such a window holds two visible stars and is left out. 0 when there is no Hubble star.
    """
    A, h = image(cluster)
    s = sky_level(A)
    X, Y, G = peaks(A, s + SKY_LIMIT)
    P = donors(A, X, Y, G)[0]
    stars, light, cos, offset = hubble(cluster, A, h, X, Y, G)
    tree, top = cKDTree(stars), gaussian_filter(P, 1.0).max()

    def sky(x, y):
        ra, dec = celestial(h, np.asarray(x, float), np.asarray(y, float))
        return np.c_[ra * cos, dec] * 3600 + offset

    x, y = places[:, 0], places[:, 1]
    here, right, up = sky(x, y), sky(x + 1, y), sky(x, y + 1)
    out = np.full(len(x), np.nan)
    for i, p in enumerate(here):
        covered = all(len(tree.query_ball_point(p + np.array(d) * 8.0, 4.0)) >= 2 for d in ((1, 0), (-1, 0), (0, 1), (0, -1)))
        if len(tree.query_ball_point(p, 6.0)) < 8 or not covered:
            continue
        near = np.array(tree.query_ball_point(p, RADIUS), int)
        if not len(near):
            out[i] = 0.0
            continue
        main = near[light[near].argmax()]
        dx, dy = np.linalg.solve(np.c_[right[i] - p, up[i] - p], stars[main] - p)
        u, v = int(round(x[i])), int(round(y[i]))
        rows, columns = yy25 - (y[i] + dy - v), xx25 - (x[i] + dx - u)
        W = np.maximum(A[v - 12:v + 13, u - 12:u + 13], -1e4) - light[main] * map_coordinates(P, [rows + 12, columns + 12], order=3, mode="constant")
        g = gaussian_filter(W, 1.0)
        second = (g == maximum_filter(g, 5)) & (np.hypot(columns, rows) < RADIUS / 0.25) & (g > s + SKY_LIMIT) & (g - s > left * light[main] * top)
        out[i] = np.nan if second.any() else light[main]
    return out
