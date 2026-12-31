"""Depth-dependent cost model and net annual value (Eq. 3 and Eq. 7)."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist


def capital_recovery_factor(rate: float, years: int) -> float:
    g = (1.0 + rate) ** years
    return rate * g / (g - 1.0)


def mst_length(xy) -> float:
    """Inter-array cable length (m) approximated by a minimum spanning tree."""
    xy = np.asarray(xy, dtype=float)
    if len(xy) < 2:
        return 0.0
    return float(minimum_spanning_tree(cdist(xy, xy)).sum())


@dataclass
class CostModel:
    turbine_cost: float          # C_tb, million EUR per turbine (incl. installation, substation share)
    cable_cost: float            # c_cb, million EUR per km
    rated_power: float           # MW
    discount_rate: float = 0.07
    lifetime: int = 25
    om_eur_per_kw: float = 75.0
    price_eur_per_mwh: float = 85.0
    fd_base: float = 0.30        # C_fd(z) = P_r (fd_base + fd_slope z) million EUR
    fd_slope: float = 0.015

    @property
    def crf(self) -> float:
        return capital_recovery_factor(self.discount_rate, self.lifetime)

    def foundation_cost(self, depth):
        return self.rated_power * (self.fd_base + self.fd_slope * np.asarray(depth, dtype=float))

    def om_cost(self, n: int) -> float:
        return self.om_eur_per_kw * self.rated_power * 1e3 * n

    def annual_cost(self, xy, depth) -> float:
        """Annualised cost C_ann in EUR."""
        capex = (len(xy) * self.turbine_cost + self.foundation_cost(depth).sum()
                 + self.cable_cost * mst_length(xy) / 1e3) * 1e6
        return self.crf * capex + self.om_cost(len(xy))

    def net_value(self, aep_mwh: float, ann_cost: float) -> float:
        return self.price_eur_per_mwh * aep_mwh - ann_cost

    @staticmethod
    def lcoe(aep_mwh: float, ann_cost: float) -> float:
        return ann_cost / max(aep_mwh, 1e-9)


COST_PRESETS = {
    "iea15": dict(turbine_cost=33.5, cable_cost=0.45),
    "v80": dict(turbine_cost=4.2, cable_cost=0.30),
}


def make_cost_model(turbine_key: str, turbine, overrides=None) -> CostModel:
    kw = dict(COST_PRESETS[turbine_key])
    kw.update(overrides or {})
    return CostModel(rated_power=turbine.rated_power, **kw)
