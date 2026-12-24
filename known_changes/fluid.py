"""The exam for image pairs of a seeded flow.

A window holds four images of 160 x 160 pixels: A and B at two successive moments, `fixed`, the pattern that belongs to
the camera side and never moves, and `background`, the median of the recording. The program reads the central 128 x 128
pixels of A, B and the background. Every displacement is made in three ways, and the judged error of a program is the
largest of the three.
"""
import numpy as np
from scipy.ndimage import shift as spline_shift

from . import displacements
from .programs import call, load

SIZE, READ, INNER = 160, 128, 24
RIM = (SIZE - READ) // 2
CAP = 2.0
WAYS = ("Fourier shift", "cubic spline", "whole pixels")


def read_by_program(image):
    return image[RIM:RIM + READ, RIM:RIM + READ].astype(float)


def answer(program, A, B, background):
    return call(program, [read_by_program(q) for q in (A, B, background)], 2, limit=24)


def move(image, d, way):
    """Displace an image by d = (columns, rows) in one of the three ways."""
    if way == 0:
        k = np.fft.fftfreq(SIZE)
        return np.fft.ifft2(np.fft.fft2(image) * np.exp(-2j * np.pi * (k[None] * d[0] + k[:, None] * d[1]))).real
    if way == 1:
        return spline_shift(image, (d[1], d[0]), order=3, mode="nearest")
    return np.roll(image, (int(d[1]), int(d[0])), (0, 1))


def whole_pixels(D):
    """Round the four displacements to whole pixels, none of them zero and the two directions not parallel."""
    out = []
    for d in D:
        r = np.round(d)
        out.append(r if r.any() else np.sign(d) * (np.abs(d) == np.abs(d).max()))
    if abs(out[1][0] * out[3][1] - out[1][1] * out[3][0]) < 0.5:
        r = np.round(np.array([-out[1][1], out[1][0]]) / max(1, np.hypot(*out[1])))
        out[3] = r if r.any() else np.array([0.0, 1.0])
    return out


def follow(mask, velocity):
    """Move a mask with the flow, in whole pixels."""
    e = np.round(np.clip(velocity, -12, 12)).astype(int)
    return np.roll(mask, (e[1], e[0]), (0, 1))


def halves(A, B, background, velocity, seed):
    """Two recordings with a random half of the particles each; the other half is replaced by the background."""
    blocks = (np.random.default_rng(seed + 5).permutation(400) < 200).reshape(20, 20)
    first = np.kron(blocks, np.ones((8, 8))) > 0
    second = follow(first, velocity)
    return [(np.where(a, A, background), np.where(b, B, background)) for a, b in ((first, second), (~first, ~second))]


def exam(program, A, B, fixed, background, typical, top_speed, difference, seed):
    """Squared error of one window for each way, split into (response, leak, split).

    typical      median answer of the starting programs, the speed at which a wrong response counts
    difference   motion of the surroundings minus motion of the centre, from the starting programs
    """
    plain = answer(program, A, B, background)
    velocity = np.nan_to_num(plain)
    centre = np.zeros((SIZE, SIZE), bool)
    centre[SIZE // 2 - INNER // 2:SIZE // 2 + INNER // 2, SIZE // 2 - INNER // 2:SIZE // 2 + INNER // 2] = True
    centre = follow(centre, velocity)
    a, b = [answer(program, *pair, background) for pair in halves(A, B, background, velocity, seed)]
    split = np.sum((a - b) ** 2) / 4
    out = []
    for way in range(3):
        D = displacements.in_the_plane(typical, top_speed, np.random.default_rng(seed + 77))
        response, leak = [], []
        for d in whole_pixels(D) if way == 2 else D:
            pushed = move(B - fixed, d, way) + fixed
            all_moved = answer(program, A, pushed, background) - plain
            around_moved = answer(program, A, np.where(centre, B, pushed), background) - plain
            response.append(np.sum((all_moved - d) ** 2) / np.sum(d ** 2) * np.sum(typical ** 2))
            leak.append(np.sum(around_moved ** 2) / np.sum(d ** 2) * np.sum(difference ** 2))
        out.append((np.mean(response), np.mean(leak), split))
    return out


def part(job):
    path, windows, idx = job
    program, Z = load(path), np.load(windows)
    Z = {k: Z[k] for k in Z.files}
    return idx, np.array([exam(program, *(Z[k][i].astype(float) for k in "ABFG"), Z["V"][i], float(Z["vmax"][i]), Z["dif"][i], int(Z["q"][i])) for i in idx])


def judged_error(terms, Z):
    """Error in pixels: mean over recordings for each way, then the worst way."""
    e = np.minimum(np.sqrt(np.nan_to_num(terms.sum(2), nan=CAP ** 2)), CAP)
    by_way = np.array([np.mean([e[Z["g"] == r, w].mean() for r in np.unique(Z["g"])]) for w in range(3)])
    return by_way.max(), "pixels", dict(zip(WAYS, by_way.round(4)))
