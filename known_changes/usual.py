"""The label-free scores that the four fields normally use. Lower is better for all of them."""
import numpy as np

from . import spectra
from .programs import call, load


def mismatch(P, Q):
    """One minus the correlation of two images or spectra."""
    P, Q = P - P.mean(), Q - Q.mean()
    return 1 - float((P * Q).sum() / (np.sqrt((P * P).sum() * (Q * Q).sum()) + 1e-12))


def fluid(program, Z, i):
    """Move the second image back by the reported displacement and compare the central 24 x 24 pixels."""
    A, B, G = (Z[k][i].astype(float) for k in "ABG")
    v = call(program, [q[16:144, 16:144] for q in (A, B, G)], 2)
    if np.isnan(v).any():
        return 1.0
    k, v = np.fft.fftfreq(160), np.clip(v, -12, 12)
    back = np.fft.ifft2(np.fft.fft2(B - G) * np.exp(2j * np.pi * (k[None] * v[0] + k[:, None] * v[1]))).real
    return mismatch((A - G)[68:92, 68:92], back[68:92, 68:92])


def events(program, Z, i):
    """Contrast of the event picture without correction divided by that with correction (inverse flow warp loss)."""
    s = slice(Z["off"][i], Z["off"][i + 1])
    x, y, t, p = (Z[k][s].astype(float) for k in "xytp")
    k = (np.abs(x) < 32) & (np.abs(y) < 32)
    order = np.argsort(t[k], kind="stable")
    x, y, t, p = (q[k][order] for q in (x, y, t, p))
    v = call(program, [x, y, t, p], 2)
    if np.isnan(v).any():
        return 5.0

    def contrast(v):
        X, Y = np.round(x - v[0] * t + 32).astype(int), np.round(y - v[1] * t + 32).astype(int)
        k = (X >= 0) & (X < 64) & (Y >= 0) & (Y < 64)
        return np.bincount(Y[k] * 64 + X[k], minlength=4096).var()

    return min(contrast((0.0, 0.0)) / (contrast(v) + 1e-9), 5.0)


def spectrum(program, Z, i):
    """Move the first spectrum by the reported velocity and compare it with the second."""
    A, B, T = (Z[k][i].astype(float) for k in "ABT")
    v = spectra.answer(program, A, B, T)
    if np.isnan(v):
        return 1.0
    x = np.arange(spectra.SIZE)
    moved = np.interp(x - np.clip(v / spectra.STEP, -120, 120), x, A / spectra.envelope(A))
    return mismatch(spectra.read_by_program(moved), spectra.read_by_program(B / spectra.envelope(B)))


def stars(program, Z, i):
    """Subtract a star of the reported light and measure what is left in the central 11 x 11 pixels."""
    S, P, sd = Z["S"][i].astype(float), Z["P"][Z["g"][i]], float(Z["sd"][Z["g"][i]])
    f = call(program, [S[8:56, 8:56], P, sd], 1)[0]
    if np.isnan(f):
        return 5.0
    model = np.zeros((64, 64))
    model[20:45, 20:45] = P
    left = (S - f * model)[27:38, 27:38]
    left = left - np.median(left)
    return min(float(np.sqrt(np.mean(left ** 2)) / max(abs(f) * P.max(), 1e-9)), 5.0)


SCORES = {"fluid": fluid, "events": events, "spectra": spectrum, "stars": stars}


def part(job):
    field, path, windows, idx = job
    program, Z = load(path), np.load(windows)
    Z = {k: Z[k] for k in Z.files}
    return idx, np.array([SCORES[field](program, Z, i) for i in idx])


def total(scores, Z):
    """Mean over recordings of the mean over windows."""
    by_recording = {str(r): scores[Z["g"] == r].mean() for r in np.unique(Z["g"])}
    return np.mean(list(by_recording.values())), {k: round(float(v), 5) for k, v in by_recording.items()}
