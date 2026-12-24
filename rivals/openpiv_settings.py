"""OpenPIV 0.27.1 (window deformation) with the 52 settings of the paper.

A setting is run on a pair of 256 x 256 pixel crops; the answer at a place is read from the vector field. The first 24
settings read the field at one point, the other 28 average it over the central 10 x 10 pixels, as the reference does.
"""
import numpy as np
from openpiv import filters, validation, windef
from scipy.interpolate import RegularGridInterpolator

# window sizes and overlaps of the passes
POINT = {"64-32-16": ((64, 32, 16), (32, 16, 8)), "64-32-32": ((64, 32, 32), (32, 16, 24)), "64-32-16-16": ((64, 32, 16, 16), (32, 24, 12, 12)),
         "64-48-48": ((64, 48, 48), (32, 24, 36)), "64-32-24-24": ((64, 32, 24, 24), (32, 24, 18, 18)), "64-32-12": ((64, 32, 12, 12), (32, 24, 6, 9))}
MEAN = {"64-32-12-12": ((64, 32, 12, 12), (32, 24, 6, 9)), "64-32-12-8": ((64, 32, 12, 8), (32, 24, 9, 6)), "64-32-16-8": ((64, 32, 16, 8), (32, 24, 12, 6)),
        "64-32-16-12-12": ((64, 32, 16, 12, 12), (32, 24, 12, 9, 9)), "48-24-12-12": ((48, 24, 12, 12), (36, 18, 9, 9)),
        "64-32-12-12-12-12": ((64, 32, 12, 12, 12, 12), (32, 24, 9, 9, 9, 9)), "64-32-16-10-10": ((64, 32, 16, 10, 10), (32, 24, 12, 8, 8)),
        "64-32-16-16-16": ((64, 32, 16, 16, 16), (32, 24, 12, 12, 12))}
# (group, passes, normalized correlation, background removed, threshold of the median validation, smoothing)
SETTINGS = [("point", s, n, b, 3, 0.0) for s in POINT for n in (False, True) for b in (False, True)]
SETTINGS += [("mean", s, n, True, 3, 0.0) for s in MEAN for n in (False, True)]
SETTINGS += [("mean", s, False, True, m, p) for s in ("64-32-12-12", "64-32-12-8", "64-32-16-12-12") for m, p in ((2, 0.0), (3, 0.05), (3, 0.5), (6, 0.0))]
DEFAULT = ("point", "64-32-16", False, False, 3, 0.0)        # three passes of 64, 32 and 16 pixels with half overlap


def field(a, b, setting):
    """Grid positions and displacements of one image pair."""
    group, passes, normalized, _, median, smoothing = setting
    s = windef.PIVSettings()
    s.windowsizes, s.overlap = (POINT if group == "point" else MEAN)[passes]
    s.num_iterations = len(s.windowsizes)
    s.normalized_correlation = normalized
    s.min_max_u_disp = s.min_max_v_disp = (-12, 12)
    s.sig2noise_validate = False
    s.median_threshold = median
    s.interpolation_order = 3
    if group == "point":
        s.show_all_plots, s.correlation_method = False, "circular"
    else:
        s.smoothn, s.smoothn_p = smoothing > 0, smoothing or 0.05
    x, y, u, v, ratio = windef.first_pass(a, b, s)
    u, v = (np.ma.array(q, mask=np.zeros_like(q, bool)) for q in (u, v))
    u, v = filters.replace_outliers(u, v, validation.typical_validation(u, v, ratio, s))
    for i in range(1, s.num_iterations):
        x, y, u, v, _, _ = windef.multipass_img_deform(a, b, i, x, y, u, v, s)
    return x[0], y[:, 0], np.nan_to_num(np.ma.filled(u, 0.0)), np.nan_to_num(np.ma.filled(v, 0.0))


def displacement(a, b, setting, places, background):
    """Displacement at `places` (x, y in pixels of the crop) for one image pair.

    `background` is the median of every pixel over all crops of the recording; settings that remove it subtract it first.
    """
    if setting[3]:
        a, b = (np.clip(q - background, 0, None) for q in (a, b))
    x, y, u, v = field(a, b, setting)
    offsets = np.linspace(-4.5, 4.5, 10) if setting[0] == "mean" else np.zeros(1)
    gx, gy = np.meshgrid(offsets, offsets)
    points = np.stack([np.clip(places[:, 1, None] + gy.ravel(), y[0], y[-1]), np.clip(places[:, 0, None] + gx.ravel(), x[0], x[-1])], -1)
    return np.stack([RegularGridInterpolator((y, x), q)(points).mean(1) for q in (u, v)], 1)
