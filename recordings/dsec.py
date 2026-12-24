"""Event patches and reference velocities of driving recordings (DSEC, dsec.ifi.uzh.ch; DSEC-Detection layout).

Keep every sequence in `dsec/<sequence>` with images/timestamps.txt, images/left/distorted/*.png and events/left/events.h5.
The reference is the optical flow between two frames that were aligned with the event camera, where the flow forwards and
backwards agree, as the median over the central 16 x 16 pixels.
"""
import cv2
import h5py
import hdf5plugin  # noqa: F401  (decoder for the event files)
import numpy as np

from . import folder

DEVELOPMENT = ("zurich_city_16_a", "zurich_city_18_a", "zurich_city_20_a")
TEST = ("thun_02_a", "zurich_city_17_a", "zurich_city_19_a", "zurich_city_21_a")
HALF, MARGIN, CENTRE = 32, 44, 8
REACH = HALF + MARGIN


def open_sequence(sequence):
    root = folder("dsec") / sequence
    times = np.loadtxt(root / "images" / "timestamps.txt", dtype=np.int64)
    return times, sorted((root / "images" / "left" / "distorted").glob("*.png")), h5py.File(root / "events" / "left" / "events.h5", "r")


def cut_events(f, cx, cy, t0, t1, centre):
    """Events within 76 pixels of a place and between two times (microseconds); times relative to `centre`, in seconds."""
    start, ms = int(f["t_offset"][()]), f["ms_to_idx"]
    i0, i1 = int(ms[max(0, int((t0 - start) // 1000))]), int(ms[min(len(ms) - 1, int((t1 - start) // 1000) + 1)])
    x, y = f["events/x"][i0:i1].astype(np.float32) - cx, f["events/y"][i0:i1].astype(np.float32) - cy
    t = f["events/t"][i0:i1].astype(np.int64) + start
    p = np.where(f["events/p"][i0:i1] > 0, 1, -1).astype(np.int8)
    k = (np.abs(x) < REACH) & (np.abs(y) < REACH) & (t >= t0) & (t < t1)
    return x[k], y[k], ((t[k] - centre) * 1e-6).astype(np.float64), p[k]


def patches(sequences, want, seed, exclude=()):
    """`want` patches per sequence at random frames, their places (sequence, frame, x, y) and reference velocities.

    `exclude` holds (sequence, frame) pairs that were used before; their neighbours are left out as well.
    """
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    rng, used = np.random.default_rng(seed), set(exclude)
    out, places, velocity = [], [], []
    for sequence in sequences:
        times, images, f = open_sequence(sequence)
        n, got = min(len(times), len(images)), 0
        for k in rng.permutation(np.arange(5, n - 5)):
            if got >= want:
                break
            if any((sequence, int(k) + d) in used for d in (-2, -1, 0, 1, 2)):
                continue
            t0, t1 = int(times[k]), int(times[k + 1])
            dt = (t1 - t0) * 1e-6
            if not 0.03 < dt < 0.07:
                continue
            a, b = (cv2.imread(str(images[q]), cv2.IMREAD_GRAYSCALE) for q in (k, k + 1))
            candidates = reliable_places(a, b, flow, dt)
            if not candidates:
                continue
            cx, cy, v = candidates[rng.integers(len(candidates))]
            patch = cut_events(f, cx, cy, t0, t1, (t0 + t1) / 2)
            if ((np.abs(patch[0]) < HALF) & (np.abs(patch[1]) < HALF)).sum() < 600:
                continue
            out.append(patch)
            places.append((sequence, int(k), int(cx), int(cy)))
            velocity.append(v)
            got += 1
        f.close()
    return out, places, np.array(velocity)


def reliable_places(a, b, flow, dt):
    """Places on a grid with texture, with agreement of the flow forwards and backwards, and with one motion at the centre."""
    forward, backward = flow.calc(a, b, None), flow.calc(b, a, None)
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]].astype(np.float32)
    returned = cv2.remap(backward, xx + forward[..., 0], yy + forward[..., 1], cv2.INTER_LINEAR)
    disagreement = np.linalg.norm(forward + returned, axis=2)
    gx, gy = cv2.Sobel(a, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(a, cv2.CV_32F, 0, 1) / 8
    out = []
    for cy in range(REACH, a.shape[0] - REACH, 24):
        for cx in range(REACH, a.shape[1] - REACH, 24):
            s = np.s_[cy - 12:cy + 12, cx - 12:cx + 12]
            c = np.s_[cy - CENTRE:cy + CENTRE, cx - CENTRE:cx + CENTRE]
            xy = np.mean(gx[s] * gy[s])
            texture = np.linalg.eigvalsh(np.array([[np.mean(gx[s] ** 2), xy], [xy, np.mean(gy[s] ** 2)]]))[0]
            inside = forward[c].reshape(-1, 2)
            if texture > 6 and np.median(disagreement[c]) < 0.15 and np.percentile(disagreement[c], 80) < 0.4 and inside.std(0).max() < 0.5:
                out.append((cx, cy, np.median(inside, 0) / dt))
    return out


def wide_patches(places, reach=0.1):
    """The same places with 200 ms of events, for programs that read 128 x 128 pixels."""
    out = []
    for sequence, k, cx, cy in places:
        times, _, f = open_sequence(sequence)
        centre = (int(times[k]) + int(times[k + 1])) / 2
        x, y, t, p = cut_events(f, cx, cy, centre - reach * 1e6, centre + reach * 1e6 + 1, centre)
        k = t < reach
        out.append((x[k], y[k], t[k], p[k]))
        f.close()
    return out
