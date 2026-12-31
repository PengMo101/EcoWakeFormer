"""Multi-objective metrics: non-dominated filtering, hypervolume, IGD+ and spacing."""
import numpy as np


def nondominated(points):
    """Indices of non-dominated points for maximisation of every column."""
    p = np.asarray(points, dtype=float)
    keep = []
    for i in range(len(p)):
        dom = np.all(p >= p[i], 1) & np.any(p > p[i], 1)
        if not dom.any():
            keep.append(i)
    return np.array(keep, dtype=int)


def normalise(points, ideal, nadir):
    """Map maximisation objectives to [0, 1] minimisation space (0 = ideal)."""
    return (np.asarray(ideal) - np.asarray(points)) / np.maximum(np.asarray(ideal) - np.asarray(nadir), 1e-12)


def hypervolume_2d(points_min, ref=(1.1, 1.1)):
    p = np.asarray(points_min, dtype=float)
    p = p[np.all(p < np.asarray(ref), 1)]
    if len(p) == 0:
        return 0.0
    p = p[np.argsort(p[:, 0])]
    hv, best_y = 0.0, ref[1]
    for x, y in p:
        if y < best_y:
            hv += (ref[0] - x) * (best_y - y)
            best_y = y
    return hv


def igd_plus(points_min, reference_min):
    a = np.asarray(points_min, dtype=float)
    z = np.asarray(reference_min, dtype=float)
    diff = np.maximum(a[None, :, :] - z[:, None, :], 0.0)
    return float(np.sqrt((diff ** 2).sum(-1)).min(1).mean())


def spacing(points_min):
    p = np.asarray(points_min, dtype=float)
    if len(p) < 2:
        return 0.0
    d = np.abs(p[:, None, :] - p[None, :, :]).sum(-1) + np.eye(len(p)) * 1e12
    return float(d.min(1).std())
