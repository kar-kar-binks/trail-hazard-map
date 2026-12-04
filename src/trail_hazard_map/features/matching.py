import numpy as np


def match(d1, d2, ratio=0.85):
    if len(d1) < 2 or len(d2) < 2:
        return np.zeros((0, 2), int)
    sim = d1 @ d2.T
    two = np.argpartition(-sim, 1, axis=1)[:, :2]
    vals = np.take_along_axis(sim, two, 1)
    order = np.argsort(-vals, 1)
    two = np.take_along_axis(two, order, 1)
    vals = np.take_along_axis(vals, order, 1)
    dist = np.sqrt(np.maximum(2 - 2 * vals, 0))
    rows = np.arange(len(d1))
    best = two[:, 0]
    keep = (dist[:, 0] < ratio * dist[:, 1]) & (sim.argmax(0)[best] == rows)
    return np.stack([rows[keep], best[keep]], 1)
