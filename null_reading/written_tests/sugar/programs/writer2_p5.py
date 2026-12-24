# Idea: cosine similarity to each pure sugar gives the shares, total signal above water gives the amount
import numpy as np
from scipy.signal import savgol_filter


def estimate(y, w, P, W):
    m = (w > 340) & (w < 1500)
    d = lambda s: savgol_filter(s, 15, 2, deriv=1)[m]
    dy = d(y - W)
    sim = np.zeros(4)
    for k in range(4):
        dp = d(P[k] - W)
        sim[k] = dy @ dp / (np.linalg.norm(dy) * np.linalg.norm(dp) + 1e-12)
    sim = np.clip(sim, 0, None) ** 2  # square to sharpen the contrast
    share = sim / sim.sum() if sim.sum() > 0 else np.full(4, 0.25)
    area = np.mean((y - W)[m])
    pure = np.mean((P - W)[:, m], axis=1)
    return np.clip(share * area / (share @ pure), 0, 1)
