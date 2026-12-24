"""Aperture photometry: light inside 3 pixels, sky from the ring between 10 and 16 pixels (clipped median), corrected to total light with the star profile."""
import numpy as np
Y, X = np.mgrid[-24:24, -24:24].astype(float); R = np.hypot(X, Y)
def estimate(S, P, sd):
    s = S[(R > 10) & (R < 16)]
    for _ in range(5): m = np.median(s); d = 1.4826 * np.median(np.abs(s - m)) + 1e-9; s = s[np.abs(s - m) < 2.5 * d]
    k = np.hypot(*np.mgrid[-12:13, -12:13]) <= 3; return (S[R <= 3] - np.median(s)).sum() / P[k].sum()
