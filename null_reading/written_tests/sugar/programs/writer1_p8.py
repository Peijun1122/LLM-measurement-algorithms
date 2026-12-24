# Consensus of spectral windows: each window is unmixed alone with its own straight baseline, windows that disagree are voted down, the rest pooled by precision
import numpy as np

EDGES = [(345, 500), (430, 590), (520, 680), (600, 800), (700, 900), (800, 960),
         (880, 1090), (1000, 1180), (1100, 1300), (1200, 1420), (1300, 1520),
         (2800, 3030)]


def estimate(y, w, P, W):
    y = np.asarray(y, float)
    dark = np.median(W[w < 270])
    Hs, bs = [], []
    for a, b in EDGES:
        k = (w > a) & (w < b)
        x = np.linspace(-1, 1, k.sum())
        Q = np.linalg.qr(np.column_stack([np.ones_like(x), x]))[0]
        T = np.vstack([P[:, k] - W[k], W[k], y[k] - W[k]]).T
        T = T - Q @ (Q.T @ T)                      # own offset and slope removed
        A, t = T[:, :4], T[:, 5]
        v = 64 + 0.3 * max(np.mean(y[k]) - dark, 0)
        u = np.ones(t.size)
        for _ in range(4):                         # spikes inside the window
            G = (A * u[:, None]).T @ A + 1e-6 * np.trace(A.T @ A) * np.eye(4)
            r = t - A @ np.linalg.solve(G, (A * u[:, None]).T @ t)
            s = 1.4826 * np.median(np.abs(r)) + 1e-9
            u = (np.abs(r) < 4 * s).astype(float)
        v = max(v, s * s)
        Hs.append((A * u[:, None]).T @ A / v)
        bs.append((A * u[:, None]).T @ t / v)
    Hs, bs = np.array(Hs), np.array(bs)
    q = np.ones(len(Hs))
    I = np.eye(4)
    for _ in range(15):                            # vote on whole windows
        f = np.linalg.solve(np.tensordot(q, Hs, 1) + I, q @ bs + 0.2)
        d = np.array([(b - H @ f) @ np.linalg.solve(H + I, b - H @ f)
                      for H, b in zip(Hs, bs)])    # misfit of window against consensus
        q = 1 / (1 + d / (4 * max(np.median(d) / 4, 1)))
    # brightness: total light against the light predicted by the mixture
    k = (w > 345) & (w < 1800)
    med = np.median
    g = 1.0
    for _ in range(4):
        fg = np.linalg.solve(np.tensordot(q, Hs, 1) + I, q @ bs + 0.2) / g
        mix = W[k] - dark + fg @ (P[:, k] - W[k])
        g = np.clip(med((y[k] - dark) / np.maximum(mix, 1)), 0.85, 1.15)
    return np.clip(fg, 0, 1)
