"""Gaussian wake model (Bastankhah and Porte-Agel), AEP (Eq. 1-2) and wake coupling (Eq. 9)."""
from dataclasses import dataclass
from typing import Optional

import numpy as np

HOURS_PER_YEAR = 8760.0


@dataclass
class WindRose:
    directions: np.ndarray   # (K,) meteorological "from" direction, deg clockwise from north
    speeds: np.ndarray       # (M,) bin-centre free-stream speeds (m/s)
    freq: np.ndarray         # (K, M) joint frequencies

    def energy_rose(self) -> np.ndarray:
        """Per-direction share of kinetic energy flux, used as policy input."""
        e = (self.freq * self.speeds[None, :] ** 3).sum(1)
        return e / max(e.sum(), 1e-12)


def flow_vectors(directions_deg):
    th = np.deg2rad(np.asarray(directions_deg, dtype=float))
    return np.stack([-np.sin(th), -np.cos(th)], -1)      # (K, 2) unit flow direction


def pair_offsets(src, dst, directions_deg):
    """Streamwise (x) and radial (r) offsets of each dst point relative to each src point.

    Returns arrays of shape (K, A, B) for src (A, 2) and dst (B, 2).
    """
    d = flow_vectors(directions_deg)
    n = np.stack([-d[:, 1], d[:, 0]], -1)
    delta = dst[None, :, :] - src[:, None, :]
    x = np.einsum("abj,kj->kab", delta, d)
    r = np.abs(np.einsum("abj,kj->kab", delta, n))
    return x, r


def epsilon_from_ct(ct):
    ct = np.clip(ct, 0.0, 0.999)
    s = np.sqrt(1.0 - ct)
    beta = (1.0 + s) / (2.0 * s)
    return 0.2 * np.sqrt(beta)


@dataclass
class GaussianWake:
    k_star: float = 0.0267            # 0.3837 I + 0.003678 for I = 0.06
    epsilon: Optional[float] = None   # None: 0.2 * sqrt(beta(CT))

    def deficit(self, x, r, ct, diameter):
        """Normalised velocity deficit Delta U / U (Eq. 2); zero for x <= 0."""
        eps = epsilon_from_ct(ct) if self.epsilon is None else self.epsilon
        sigma = self.k_star * np.maximum(x, 0.0) + eps * diameter
        a = np.clip(1.0 - ct / (8.0 * (sigma / diameter) ** 2), 0.0, None)
        du = (1.0 - np.sqrt(a)) * np.exp(-(r ** 2) / (2.0 * sigma ** 2))
        return np.where(x > 0.0, du, 0.0)


def aep(xy, rose: WindRose, turbine, wake: GaussianWake, return_gross=False):
    """Annual energy production in MWh with root-sum-square deficit superposition."""
    xy = np.asarray(xy, dtype=float)
    n = len(xy)
    x, r = pair_offsets(xy, xy, rose.directions)
    eye = np.eye(n, dtype=bool)
    net, gross = 0.0, 0.0
    for m, u0 in enumerate(rose.speeds):
        fk = rose.freq[:, m]
        if fk.sum() <= 0:
            continue
        d = wake.deficit(x, r, turbine.ct(u0), turbine.diameter)
        d[:, eye] = 0.0
        tot = np.sqrt((d ** 2).sum(1))                      # (K, N) deficit at each turbine
        u = np.clip(u0 * (1.0 - tot), 0.0, None)
        net += (fk[:, None] * turbine.power(u)).sum()
        gross += fk.sum() * float(turbine.power(u0)) * n
    if return_gross:
        return HOURS_PER_YEAR * net, HOURS_PER_YEAR * gross
    return HOURS_PER_YEAR * net


def wake_coupling(xy, rose: WindRose, turbine, wake: GaussianWake, dtype=np.float32):
    """Frequency-weighted wake coupling Phi (Eq. 9); Phi[i, j] is the deficit at i caused by j."""
    xy = np.asarray(xy, dtype=float)
    x, r = pair_offsets(xy, xy, rose.directions)
    down = x > 0.0
    xs, rs = x[down].astype(dtype), r[down].astype(dtype)
    kidx = np.nonzero(down)[0]
    # speed bins with equal thrust coefficient give identical normalised deficits
    groups = {}
    for m, u0 in enumerate(rose.speeds):
        groups.setdefault(round(float(turbine.ct(u0)), 10), []).append(m)
    acc = np.zeros(xs.shape, dtype=dtype)
    for ct, ms in groups.items():
        fk = rose.freq[:, ms].sum(1).astype(dtype)
        if fk.sum() <= 0 or ct <= 0:
            continue
        acc += fk[kidx] * wake.deficit(xs, rs, ct, turbine.diameter).astype(dtype)
    d = np.zeros(x.shape, dtype=dtype)
    d[down] = acc
    phi = d.sum(0).T.copy()
    np.fill_diagonal(phi, 0.0)
    return phi


def incremental_aep(placed_xy, cand_xy, rose: WindRose, turbine, wake: GaussianWake):
    """AEP (MWh) of placed + {c} for every candidate c, evaluated jointly."""
    placed_xy = np.asarray(placed_xy, dtype=float).reshape(-1, 2)
    cand_xy = np.asarray(cand_xy, dtype=float)
    t, q = len(placed_xy), len(cand_xy)
    total = np.zeros(q)
    if t:
        x_pp, r_pp = pair_offsets(placed_xy, placed_xy, rose.directions)
        x_pc, r_pc = pair_offsets(placed_xy, cand_xy, rose.directions)   # placed -> cand
        x_cp, r_cp = pair_offsets(cand_xy, placed_xy, rose.directions)   # cand -> placed
        eye = np.eye(t, dtype=bool)
    for m, u0 in enumerate(rose.speeds):
        fk = rose.freq[:, m]
        if fk.sum() <= 0:
            continue
        ct = turbine.ct(u0)
        if t:
            d_pp = wake.deficit(x_pp, r_pp, ct, turbine.diameter)
            d_pp[:, eye] = 0.0
            base_sq = (d_pp ** 2).sum(1)                                     # (K, t)
            d_cp = wake.deficit(x_cp, r_cp, ct, turbine.diameter)            # (K, q, t)
            u_p = np.clip(u0 * (1.0 - np.sqrt(base_sq[:, None, :] + d_cp ** 2)), 0.0, None)
            p_placed = turbine.power(u_p).sum(-1)                            # (K, q)
            d_pc = wake.deficit(x_pc, r_pc, ct, turbine.diameter)            # (K, t, q)
            u_c = np.clip(u0 * (1.0 - np.sqrt((d_pc ** 2).sum(1))), 0.0, None)
            p_cand = turbine.power(u_c)
        else:
            p_placed = np.zeros((len(fk), q))
            p_cand = np.full((len(fk), q), float(turbine.power(u0)))
        total += (fk[:, None] * (p_placed + p_cand)).sum(0)
    return HOURS_PER_YEAR * total
