"""photutils 3.1.1 on a whole ground-based image with the 30 settings of the paper.

The star profile and the list of detected peaks are the same as for the discovered programs (recordings/clusters.py).
"""
import warnings

import numpy as np
from astropy.modeling.fitting import TRFLSQFitter
from astropy.table import QTable
from photutils.background import Background2D, LocalBackground, MMMBackground
from photutils.detection import DAOStarFinder
from photutils.psf import ImagePSF, IterativePSFPhotometry, PSFPhotometry, SourceGrouper
from scipy.interpolate import RectBivariateSpline

from recordings import clusters

warnings.filterwarnings("ignore")
# threshold of the finder (noise levels), grouping distance (pixels), size of the fitted area, passes, ring of the
# local sky, start from the list of detected peaks, positions fixed
GRID = [dict(threshold=t, group=g, fit=s, passes=i, ring=b, start_list=True, fixed=False)
        for t in (3.0, 5.0) for g in (None, 5.0, 8.0) for s in (5, 7) for i in (1, 2, 3) for b in (None, (8, 14)) if not (i == 1 and t == 5.0)]
GRID += [dict(threshold=3.0, group=g, fit=5, passes=3, ring=None, start_list=False, fixed=False) for g in (None, 5.0)]
GRID += [dict(threshold=3.0, group=g, fit=s, passes=1, ring=b, start_list=True, fixed=True) for g in (None, 5.0, 8.0) for s in (5, 9) for b in (None, (8, 14))]
# the 30 settings that were run: threshold 3, a 5 pixel fit, one or three passes, and all settings with fixed positions
SETTINGS = [GRID[i] for i in (0, 1, 6, 7, 12, 13, 18, 19, 24, 25, 30, 31, 4, 5, 16, 17, 28, 29, *range(62, 74))]


def stars(cluster, setting, cut):
    """Positions and light (x, y, light) of all stars that the package fits inside cut = (y0, y1, x0, x1)."""
    A, _ = clusters.image(cluster)
    level = np.percentile(A, 20)
    X, Y, G = clusters.peaks(A, level + clusters.SKY_LIMIT)
    P = clusters.donors(A, X, Y, G)[0]
    y0, y1, x0, x1 = cut
    image = A[y0:y1, x0:x1]
    image = image - Background2D(image, 48, filter_size=3, bkg_estimator=MMMBackground()).background
    d = np.diff(A[:200, :200], axis=1)
    noise = 1.4826 * np.median(np.abs(d - np.median(d))) / 1.414 * 1.3
    grid, fine = np.arange(-12, 13), np.arange(-12, 12.01, 0.25)
    model = ImagePSF(np.clip(RectBivariateSpline(grid, grid, P)(fine, fine), 0, None), flux=1.0, oversampling=4)
    model.x_0.fixed = model.y_0.fixed = setting["fixed"]
    options = dict(finder=DAOStarFinder(threshold=setting["threshold"] * noise, fwhm=3.4, sharplo=-2.0, sharphi=3.0, roundlo=-2.0, roundhi=2.0),
                   grouper=SourceGrouper(setting["group"]) if setting["group"] else None, aperture_radius=3.0,
                   local_bkg_estimator=LocalBackground(*setting["ring"], MMMBackground()) if setting["ring"] else None, fitter=TRFLSQFitter())
    shape = (setting["fit"],) * 2
    fit = PSFPhotometry(model, shape, **options) if setting["passes"] == 1 else IterativePSFPhotometry(model, shape, maxiters=setting["passes"], mode="new", sub_shape=(21, 21), **options)
    if setting["start_list"]:
        inside = (X > x0 + 3) & (X < x1 - 4) & (Y > y0 + 3) & (Y < y1 - 4)
        start = QTable()
        start["x"], start["y"] = X[inside] - x0, Y[inside] - y0
        T = fit(image, init_params=start)
    else:
        T = fit(image)
    return np.c_[np.asarray(T["x_fit"], float) + x0, np.asarray(T["y_fit"], float) + y0, np.asarray(T["flux_fit"], float)]
