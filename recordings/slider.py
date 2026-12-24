"""A second event camera: DAVIS240C on a motorized slider (Event Camera Dataset, rpg.ifi.uzh.ch/davis_data.html).

Keep slider_close.zip, slider_hdr_close.zip and slider_hdr_far.zip in `slider`. The scene is flat, its distance is stated and
the position of the slider is logged, so the image velocity at every pixel follows from the camera model.
"""
import zipfile

import numpy as np

from . import folder

DISTANCE = {"slider_close": 0.231, "slider_hdr_far": 0.584, "slider_hdr_close": 0.231}         # metres, as stated
# Ratio and sideways part of the motion between the camera's own frames and the stated geometry, found from the camera's
# frames (never from events or answers of programs) after the first test had been opened. They correct the stated
# distance by 2 to 5 % and a turn of the camera of about half a degree.
CORRECTION = {"slider_close": (0.9532083525393312, 0.00879353437837352), "slider_hdr_close": (0.9783102521006377, 0.010431701506215172), "slider_hdr_far": (0.9774761353155519, 0.011409777588259225)}
WIDTH, HEIGHT, WINDOW, HALF = 240, 180, 0.05, 44


def text(scene, name):
    z = zipfile.ZipFile(folder("slider") / f"{scene}.zip")
    return z.read(next(n for n in z.namelist() if n.endswith(name))).decode()


def events(scene):
    """Rows of time, x, y, polarity; cached as a numpy file."""
    cache = folder("slider") / f"{scene}_events.npy"
    if not cache.exists():
        np.save(cache, np.array(text(scene, "events.txt").split(), float).reshape(-1, 4))
    return np.load(cache, mmap_mode="r")


def sensor_pattern(E, seed=0):
    """Pixels that fire whatever passes in front of them: typical count over 40 windows, six deviations above the sensor."""
    rng = np.random.default_rng(seed)
    counts = []
    for t in rng.uniform(E[0, 0], E[-1, 0] - WINDOW, 40):
        a, b = np.searchsorted(E[:, 0], [t, t + WINDOW])
        counts.append(np.bincount((E[a:b, 2] * WIDTH + E[a:b, 1]).astype(int), minlength=WIDTH * HEIGHT))
    typical = np.median(counts, 0)
    middle = np.median(typical)
    deviation = 1.4826 * np.median(np.abs(typical - middle))
    return np.where(typical > middle + 6 * max(deviation, 1.0), typical, 0)


def patches(scene, n, seed, least=400):
    """n random patches (x, y, t, p, own) with a rim, and their places (time, x, y). No reference is read."""
    E = np.asarray(events(scene))
    pattern, rng = sensor_pattern(E), np.random.default_rng(seed)
    out, places = [], []
    for _ in range(50 * n):
        if len(out) >= n:
            break
        t0, cx, cy = rng.uniform(E[0, 0] + 0.3, E[-1, 0] - 0.3 - WINDOW), int(rng.integers(HALF, WIDTH - HALF)), int(rng.integers(HALF, HEIGHT - HALF))
        a, b = np.searchsorted(E[:, 0], [t0, t0 + WINDOW])
        e = E[a:b]
        e = e[(np.abs(e[:, 1] - cx) < HALF) & (np.abs(e[:, 2] - cy) < HALF)]
        x, y, t, p = e[:, 1] - cx, e[:, 2] - cy, e[:, 0] - t0 - WINDOW / 2, np.where(e[:, 3] > 0, 1.0, -1.0)
        if ((np.abs(x) < 32) & (np.abs(y) < 32)).sum() < least:
            continue
        # in a pixel of the pattern, at most the typical number of events belongs to the sensor, drawn at random
        own_count = pattern[(e[:, 2] * WIDTH + e[:, 1]).astype(int)]
        shuffled = np.random.default_rng(seed + len(out)).permutation(len(x))
        pixel = ((y + 100) * 400 + x + 100).astype(int)
        order = shuffled[np.argsort(pixel[shuffled], kind="stable")]
        sorted_pixel, k = pixel[order], np.arange(len(order))
        first = np.r_[True, sorted_pixel[1:] != sorted_pixel[:-1]]
        own = np.zeros(len(x), bool)
        own[order] = k - np.maximum.accumulate(np.where(first, k, 0)) < own_count[order]
        out.append((x, y, t, p, own))
        places.append((t0 + WINDOW / 2, cx, cy))
    return out, np.array(places)


def project(K, x, y):
    """Pinhole camera with radial and tangential distortion."""
    fx, fy, cx, cy, k1, k2, p1, p2 = K[:8]
    r2 = x ** 2 + y ** 2
    d = 1 + k1 * r2 + k2 * r2 ** 2
    return fx * (x * d + 2 * p1 * x * y + p2 * (r2 + 2 * x ** 2)) + cx, fy * (y * d + p1 * (r2 + 2 * y ** 2) + 2 * p2 * x * y) + cy


def reference(scene, places, corrected=True):
    """Image velocity in pixels per second from the logged motion of the slider."""
    K = np.array(text(scene, "calib.txt").split(), float)
    pose = np.array([line.split() for line in text(scene, "groundtruth.txt").strip().split("\n")], float)
    z, out = DISTANCE[scene], []
    for t, cx, cy in places:
        near = np.abs(pose[:, 0] - t) < 0.15
        V = np.polyfit(pose[near, 0] - t, pose[near, 1:4], 1)[0]
        x, y = (cx - K[2]) / K[0], (cy - K[3]) / K[1]
        for _ in range(20):
            u, v = project(K, x, y)
            x, y = x + (cx - u) / K[0], y + (cy - v) / K[1]
        h = 1e-4
        a, b = project(K, x - h * V[0] / z, y - h * V[1] / z), project(K, x + h * V[0] / z, y + h * V[1] / z)
        out.append(((a[0] - b[0]) / (2 * h), (a[1] - b[1]) / (2 * h)))
    out = np.array(out)
    if corrected:
        s, w = CORRECTION[scene]
        out = out @ np.array([[s, w], [-w, s]])
    return out
