"""Multi-source ecological risk field (Eq. 4-6) and PBR limits (Table 4)."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.signal import fftconvolve

SPECIES = ["northern_gannet", "kittiwake", "herring_gull", "lesser_black_backed_gull"]

# Table 4 (central values). Turbine-dependent entries are keyed by turbine id.
SPECIES_PARAMS = {
    "flight_speed": np.array([14.9, 13.1, 12.8, 13.1]),                  # m/s
    "active_hours": np.array([5530.0, 6610.0, 6610.0, 6610.0]),          # h/yr
    "avoidance": np.array([0.989, 0.989, 0.994, 0.995]),
    "vulnerability": np.array([0.35, 0.15, 0.25, 0.25]),
    "rotor_height_share": {
        "v80": np.array([0.072, 0.061, 0.196, 0.183]),
        "iea15": np.array([0.081, 0.068, 0.243, 0.229]),
    },
    "p_collision": {
        "v80": np.array([0.081, 0.072, 0.078, 0.076]),
        "iea15": np.array([0.046, 0.041, 0.044, 0.043]),
    },
    "population": np.array([456e3, 828e3, 465e3, 209e3]),
    "r_max": np.array([0.099, 0.144, 0.151, 0.132]),
}


def potential_biological_removal(n_pop, r_max, cov=0.2, recovery_factor=0.5):
    """PBR = 0.5 R_max N_min F_R with N_min the 20th percentile of a lognormal estimate."""
    n_min = n_pop / np.exp(0.842 * np.sqrt(np.log(1.0 + cov ** 2)))
    return 0.5 * r_max * n_min * recovery_factor


def collision_rate(density_km2, turbine_key: str, turbine):
    """Simplified Band model (Eq. 4): birds per year per turbine.

    density_km2 has shape (S, ...) in birds per km^2.
    """
    p = SPECIES_PARAMS
    r = turbine.radius
    shape = (-1,) + (1,) * (np.ndim(density_km2) - 1)
    rho = np.asarray(density_km2) * 1e-6
    transits = (rho * p["rotor_height_share"][turbine_key].reshape(shape) / (2.0 * r)
                * p["flight_speed"].reshape(shape) * np.pi * r ** 2
                * p["active_hours"].reshape(shape) * 3600.0)
    return (1.0 - p["avoidance"].reshape(shape)) * p["p_collision"][turbine_key].reshape(shape) * transits


@dataclass
class NoiseModel:
    source_level: float = 203.0     # dB re 1 uPa^2 s at 1 m
    spreading: float = 15.0
    absorption: float = 4e-4        # dB/m
    threshold: float = 140.0        # dB re 1 uPa^2 s

    def received_level(self, d):
        d = np.maximum(d, 1.0)
        return self.source_level - self.spreading * np.log10(d) - self.absorption * d

    def disturbance_radius(self) -> float:
        return brentq(lambda d: self.received_level(d) - self.threshold, 1.0, 1e6)


def porpoise_exposure(density_padded_km2, cell_m: float, pad: int, radius_m: float):
    """Number of porpoises above the threshold for one pile at each cell (Eq. 5).

    density_padded_km2 covers the zone buffered by ``pad`` cells (assessment domain).
    """
    rc = radius_m / cell_m
    k = int(np.ceil(rc))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    disc = ((xx ** 2 + yy ** 2) <= rc ** 2).astype(float)
    area_km2 = (cell_m / 1e3) ** 2
    conv = fftconvolve(density_padded_km2 * area_km2, disc, mode="same")
    g = density_padded_km2.shape[0] - 2 * pad
    return np.clip(conv[pad:pad + g, pad:pad + g], 0.0, None)


def habitat_disturbance(sensitivity, radius_m: float):
    """Sensitivity-weighted disturbed seabed area (km^2) of the disc D(x_i)."""
    return np.asarray(sensitivity) * np.pi * radius_m ** 2 / 1e6


def risk_per_cell(collision, exposure, habitat, ref_cells, weights):
    """Per-turbine contribution to R (Eq. 6), normalised by a reference layout so that R(ref) = 1.

    collision: (S, C), exposure: (C,), habitat: (C,).
    """
    nu = SPECIES_PARAMS["vulnerability"]
    wb, wm, wh = weights
    bird = (nu[:, None] * collision).sum(0)
    b_bar = bird[ref_cells].sum()
    m_bar = exposure[ref_cells].sum()
    h_bar = habitat[ref_cells].sum()
    return wb * bird / b_bar + wm * exposure / m_bar + wh * habitat / h_bar
