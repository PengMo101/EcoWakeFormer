"""Reference and greedy baselines evaluated with the same models."""
import numpy as np

from .site import Instance
from .wake import incremental_aep


def reference_grid(inst: Instance):
    return np.asarray(inst.ref_cells)


def greedy(inst: Instance, omega=(0.7, 0.3), respect_pbr=True):
    """Place each turbine at the admissible cell with the largest scalarised increment.

    The cable increment is approximated by the distance to the nearest placed turbine.
    With respect_pbr, cells that would push any species above its PBR share are skipped
    whenever an alternative exists.
    """
    cost = inst.cost
    turb = inst.turbine
    mask = inst.allowed.copy()
    util = np.zeros(len(inst.pbr))
    placed = []
    aep_now = 0.0
    per_turbine = cost.crf * (cost.turbine_cost * 1e6) + cost.om_cost(1)
    for _ in range(inst.n_turbines):
        cand = np.flatnonzero(mask)
        if len(cand) == 0:
            break
        if respect_pbr:
            ok = np.all(util[:, None] + inst.collision[:, cand] / inst.pbr[:, None] <= 1.0, 0)
            if ok.any():
                cand = cand[ok]
        xy = inst.coords[cand]
        aep_new = incremental_aep(inst.coords[placed], xy, inst.rose, turb, inst.wake)
        if placed:
            d_near = np.min(np.linalg.norm(xy[:, None] - inst.coords[placed][None], axis=-1), 1)
        else:
            d_near = np.zeros(len(cand))
        d_cost = (per_turbine + cost.crf * 1e6 * (cost.foundation_cost(inst.depth[cand])
                                                  + cost.cable_cost * d_near / 1e3))
        d_value = cost.price_eur_per_mwh * (aep_new - aep_now) - d_cost
        score = omega[0] * d_value / inst.v_ref - omega[1] * inst.risk[cand]
        j = int(np.argmax(score))
        c = cand[j]
        placed.append(c)
        aep_now = aep_new[j]
        util += inst.collision[:, c] / inst.pbr
        mask &= np.linalg.norm(inst.coords - inst.coords[c], axis=1) >= inst.min_spacing_m - 1e-6
    return np.asarray(placed, dtype=int)
