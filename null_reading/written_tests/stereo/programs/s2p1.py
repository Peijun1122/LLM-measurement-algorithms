import numpy as np

def estimate(L, R):
    L = np.asarray(L, dtype=np.float32)
    R = np.asarray(R, dtype=np.float32)

    # Use a centred 49x49 window to emphasize the point near the centre.
    y0, y1 = 8, 57
    x0, x1 = 8, 57
    A = L[y0:y1, x0:x1]

    best_d = 0
    best_cost = np.inf

    for d in range(61):
        shift = 64 - d  # L column c corresponds to R column c + 64 - d
        B = R[y0:y1, x0 + shift:x1 + shift]
        diff = A - B
        diff -= diff.mean()  # tolerate a small global brightness offset
        cost = np.mean(np.abs(diff))

        if cost < best_cost:
            best_cost = cost
            best_d = d

    return float(best_d)
