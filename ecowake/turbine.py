"""Turbine power and thrust curves.

The curves are smooth analytic approximations of the reference turbines used in
the paper. Tabulated curves (e.g. from the IEA-15-240-RWT repository or PyWake)
can be used instead by subclassing ``Turbine`` and overriding ``power``/``ct``.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Turbine:
    name: str
    diameter: float          # rotor diameter D (m)
    hub_height: float        # m
    rated_power: float       # MW
    cut_in: float            # m/s
    rated_speed: float       # m/s
    cut_out: float           # m/s
    ct_max: float = 0.80     # thrust coefficient below rated speed
    power_law: str = "u3"    # "u3": P ~ u^3, "iea37": P ~ ((u-ci)/(ur-ci))^3
    constant_ct: Optional[float] = None

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    def power(self, u):
        """Electrical power (MW) at inflow speed u (m/s)."""
        u = np.asarray(u, dtype=float)
        if self.power_law == "iea37":
            frac = ((u - self.cut_in) / (self.rated_speed - self.cut_in)) ** 3
        else:
            frac = (u ** 3 - self.cut_in ** 3) / (self.rated_speed ** 3 - self.cut_in ** 3)
        p = np.where((u >= self.cut_in) & (u < self.rated_speed), self.rated_power * frac, 0.0)
        p = np.where((u >= self.rated_speed) & (u <= self.cut_out), self.rated_power, p)
        return p

    def ct(self, u):
        """Thrust coefficient at free-stream speed u (m/s), bounded by ct_max."""
        u = np.asarray(u, dtype=float)
        if self.constant_ct is not None:
            return np.full_like(u, self.constant_ct)
        above = self.ct_max * (self.rated_speed / np.maximum(u, 1e-6)) ** 3
        ct = np.where(u < self.rated_speed, self.ct_max, above)
        return np.where((u >= self.cut_in) & (u <= self.cut_out), ct, 0.0)


TURBINES = {
    "iea15": Turbine("IEA-15MW", 240.0, 150.0, 15.0, 3.0, 10.59, 25.0, ct_max=0.80),
    "v80": Turbine("V80", 80.0, 70.0, 2.0, 4.0, 15.0, 25.0, ct_max=0.80),
    "iea37": Turbine("IEA37-3.35MW", 130.0, 110.0, 3.35, 4.0, 9.8, 25.0,
                     power_law="iea37", constant_ct=8.0 / 9.0),
}
