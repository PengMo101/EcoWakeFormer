"""Site model: decision grid, rasters, constraints, reference layout and instance generator."""
from dataclasses import dataclass, field

import numpy as np
from matplotlib.path import Path
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist

from .cost import CostModel, make_cost_model
from .ecology import (NoiseModel, SPECIES, collision_rate, habitat_disturbance,
                      porpoise_exposure, risk_per_cell)
from .turbine import TURBINES
from .wake import GaussianWake, WindRose, aep, wake_coupling

N_RASTER = 9   # allowed, depth, risk, 4 x PBR utilisation, porpoise, habitat
N_SPECIES = len(SPECIES)


@dataclass
class SiteConfig:
    grid: int = 24
    cell_D: float = 1.5                 # cell size Delta in rotor diameters
    min_spacing_D: float = 4.0
    ref_spacing_D: float = 6.0          # spacing of the staggered reference grid
    depth_limits: tuple = (20.0, 45.0)
    n_directions: int = 12
    speed_bins: tuple = (3.0, 25.0, 2.0)
    risk_weights: tuple = (0.4, 0.3, 0.3)
    pbr_fraction: float = 1.0
    capacity_factor: float = 1.3        # zone must hold capacity_factor * N staggered positions
    habitat_radius_m: float = 150.0
    turbulence_intensity: float = 0.06
    noise: dict = field(default_factory=dict)
    cost: dict = field(default_factory=dict)

    @property
    def wake(self) -> GaussianWake:
        return GaussianWake(k_star=0.3837 * self.turbulence_intensity + 0.003678)


@dataclass
class Instance:
    """One layout problem on a G x G decision grid (cell index c = row * G + col)."""
    G: int
    cell_m: float
    turbine_key: str
    n_turbines: int
    min_spacing_m: float
    coords: np.ndarray        # (C, 2) cell centres (m)
    allowed: np.ndarray       # (C,) zone minus exclusions and depth limits
    depth: np.ndarray         # (C,)
    collision: np.ndarray     # (S, C) birds per year for one turbine at the cell
    exposure: np.ndarray      # (C,) porpoises exposed by one pile at the cell
    habitat: np.ndarray       # (C,) sensitivity-weighted disturbed area (km^2)
    risk: np.ndarray          # (C,) contribution of one turbine to R
    pbr: np.ndarray           # (S,) site share of PBR
    rose: WindRose
    wake: GaussianWake
    cost: CostModel
    phi: np.ndarray           # (C, C) wake coupling
    ref_cells: np.ndarray     # (N,) staggered reference grid
    aep_ref: float = 0.0
    v_ref: float = 0.0
    raster: np.ndarray = None  # (N_RASTER, G, G) policy input

    @property
    def turbine(self):
        return TURBINES[self.turbine_key]

    @property
    def n_cells(self) -> int:
        return self.G * self.G

    def evaluate(self, cells, omega=(0.7, 0.3)):
        """Evaluate a layout given as base-frame cell indices."""
        cells = np.asarray([c for c in cells if c >= 0], dtype=int)
        xy = self.coords[cells]
        a, gross = aep(xy, self.rose, self.turbine, self.wake, return_gross=True)
        c_ann = self.cost.annual_cost(xy, self.depth[cells])
        v = self.cost.net_value(a, c_ann)
        r = float(self.risk[cells].sum())
        util = self.collision[:, cells].sum(1) / self.pbr
        d = cdist(xy, xy) + np.eye(len(xy)) * 1e12
        geometric_ok = bool(self.allowed[cells].all() and (d.min() >= self.min_spacing_m - 1e-6))
        complete = len(cells) == self.n_turbines
        return dict(
            aep=a, wake_loss=1.0 - a / max(gross, 1e-9), ann_cost=c_ann, value=v,
            lcoe=self.cost.lcoe(a, c_ann), risk=r, util=util, rho_max=float(util.max()),
            feasible=bool(complete and geometric_ok and util.max() <= 1.0 + 1e-9),
            complete=complete,
            scalar=omega[0] * v / self.v_ref - omega[1] * r,
        )


# ---------------------------------------------------------------------------
# symmetry transformations
# ---------------------------------------------------------------------------
def _apply_transform(v, t):
    vx, vy = v[..., 0].copy(), v[..., 1].copy()
    if t >= 4:
        vx = -vx
    for _ in range(t % 4):
        vx, vy = -vy, vx
    return np.stack([vx, vy], -1)


def grid_permutation(G: int, t: int) -> np.ndarray:
    """perm[a] = base cell that is mapped to cell a by rigid transformation t (0..7)."""
    idx = np.arange(G * G)
    iy, ix = np.divmod(idx, G)
    v = np.stack([2 * ix - (G - 1), 2 * iy - (G - 1)], -1)
    w = _apply_transform(v, t)
    a = ((w[:, 1] + G - 1) // 2) * G + (w[:, 0] + G - 1) // 2
    perm = np.empty_like(idx)
    perm[a] = idx
    return perm


def rose_permutation(directions_deg, t: int) -> np.ndarray:
    """kperm[k'] = base direction bin mapped to bin k' by transformation t."""
    th = np.deg2rad(directions_deg)
    v = np.stack([np.sin(th), np.cos(th)], -1)
    w = _apply_transform(v, t)
    ang = np.rad2deg(np.arctan2(w[:, 0], w[:, 1])) % 360.0
    diff = np.abs((ang[:, None] - np.asarray(directions_deg)[None, :] + 180.0) % 360.0 - 180.0)
    k_new = diff.argmin(1)
    kperm = np.empty(len(directions_deg), dtype=int)
    kperm[k_new] = np.arange(len(directions_deg))
    return kperm


# ---------------------------------------------------------------------------
# instance construction
# ---------------------------------------------------------------------------
def staggered_reference(allowed, G, spacing_cells, n):
    """Staggered grid with n points inside the admissible cells, or None if it does not fit."""
    s = int(np.ceil(spacing_cells))
    best = None
    for oy in range(s):
        for ox in range(s):
            pts = []
            for j, iy in enumerate(range(oy, G, s)):
                for ix in range(ox + (s // 2) * (j % 2), G, s):
                    c = iy * G + ix
                    if allowed[c]:
                        pts.append(c)
            if best is None or len(pts) > len(best):
                best = pts
    if best is None or len(best) < n:
        return None
    best = np.array(best)
    iy, ix = np.divmod(best, G)
    cy, cx = iy.mean(), ix.mean()
    order = np.argsort((iy - cy) ** 2 + (ix - cx) ** 2, kind="stable")
    return np.sort(best[order[:n]])


def build_instance(cfg: SiteConfig, turbine_key, n_turbines, zone, exclusion, depth,
                   bird_density, porpoise_density_padded, pad, habitat_sensitivity, rose):
    """Assemble an instance from rasters on the decision grid.

    zone, exclusion: (G, G) bool; depth (G, G) m; bird_density (S, G, G) birds/km^2;
    porpoise_density_padded (G + 2 pad, G + 2 pad) animals/km^2; habitat_sensitivity (G, G) in [0, 1].
    Returns None if the staggered reference grid cannot hold n_turbines or V_ref <= 0.
    """
    turb = TURBINES[turbine_key]
    G = zone.shape[0]
    cell_m = cfg.cell_D * turb.diameter
    zmin, zmax = cfg.depth_limits
    allowed = (zone & ~exclusion & (depth >= zmin) & (depth <= zmax)).ravel()
    spacing_cells = cfg.min_spacing_D / cfg.cell_D
    capacity = int(np.ceil(cfg.capacity_factor * n_turbines))
    if staggered_reference(allowed, G, spacing_cells, capacity) is None:
        return None
    ref = staggered_reference(allowed, G, cfg.ref_spacing_D / cfg.cell_D, n_turbines)
    if ref is None:
        return None

    iy, ix = np.divmod(np.arange(G * G), G)
    coords = np.stack([(ix + 0.5) * cell_m, (iy + 0.5) * cell_m], -1)
    collision = collision_rate(bird_density, turbine_key, turb).reshape(N_SPECIES, -1)
    noise = NoiseModel(**cfg.noise)
    exposure = porpoise_exposure(porpoise_density_padded, cell_m, pad,
                                 noise.disturbance_radius()).ravel()
    habitat = habitat_disturbance(habitat_sensitivity, cfg.habitat_radius_m).ravel()
    risk = risk_per_cell(collision, exposure, habitat, ref, cfg.risk_weights)
    pbr = cfg.pbr_fraction * n_turbines * collision[:, allowed].mean(1)

    cost = make_cost_model(turbine_key, turb, cfg.cost)
    wake = cfg.wake
    inst = Instance(G=G, cell_m=cell_m, turbine_key=turbine_key, n_turbines=n_turbines,
                    min_spacing_m=cfg.min_spacing_D * turb.diameter, coords=coords,
                    allowed=allowed, depth=depth.ravel(), collision=collision,
                    exposure=exposure, habitat=habitat, risk=risk, pbr=pbr, rose=rose,
                    wake=wake, cost=cost, phi=None, ref_cells=ref)
    a_ref = aep(coords[ref], rose, turb, wake)
    v_ref = cost.net_value(a_ref, cost.annual_cost(coords[ref], inst.depth[ref]))
    if v_ref <= 0:
        return None
    inst.aep_ref, inst.v_ref = a_ref, v_ref
    inst.phi = wake_coupling(coords, rose, turb, wake)

    util = collision * n_turbines / pbr[:, None]
    raster = np.concatenate([
        allowed[None].astype(float),
        ((inst.depth - zmin) / (zmax - zmin))[None],
        (risk * n_turbines)[None],
        util,
        (exposure / max(exposure.mean(), 1e-12))[None],
        habitat_sensitivity.ravel()[None],
    ], 0).reshape(N_RASTER, G, G)
    inst.raster = raster.astype(np.float32)
    return inst


# ---------------------------------------------------------------------------
# synthetic generator
# ---------------------------------------------------------------------------
def _smooth(rng, shape, sigma):
    f = gaussian_filter(rng.standard_normal(shape), sigma, mode="reflect")
    return (f - f.min()) / (f.max() - f.min() + 1e-12)


def synthetic_rose(rng, n_dir, speed_bins):
    lo, hi, step = speed_bins
    edges = np.arange(lo, hi + 1e-9, step)
    centres = 0.5 * (edges[:-1] + edges[1:])
    dirs = np.arange(n_dir) * 360.0 / n_dir
    th = np.deg2rad(dirs)
    mu1 = np.deg2rad(rng.uniform(200, 280))
    mu2 = mu1 + np.deg2rad(rng.uniform(120, 200))
    f_dir = (np.exp(2.0 * np.cos(th - mu1)) + 0.5 * np.exp(2.0 * np.cos(th - mu2)) + 0.3)
    f_dir /= f_dir.sum()
    a0 = rng.uniform(10.0, 11.5)
    shape = 2.2
    freq = np.zeros((n_dir, len(centres)))
    for k in range(n_dir):
        a = a0 * (0.9 + 0.2 * f_dir[k] / f_dir.max())
        cdf = 1.0 - np.exp(-(edges / a) ** shape)
        freq[k] = f_dir[k] * np.diff(cdf)
    return WindRose(dirs, centres, freq)


def generate_instance(rng, cfg: SiteConfig, n_turbines, turbine_key="iea15", max_tries=50):
    """Procedurally generated zone with synthetic ecological rasters."""
    G = cfg.grid
    turb = TURBINES[turbine_key]
    cell_m = cfg.cell_D * turb.diameter
    yy, xx = np.mgrid[0:G, 0:G] + 0.5
    pts = np.stack([xx.ravel(), yy.ravel()], -1)
    noise = NoiseModel(**cfg.noise)
    pad = int(np.ceil(noise.disturbance_radius() / cell_m)) + 1
    for _ in range(max_tries):
        centre = G / 2 + rng.uniform(-0.05, 0.05, 2) * G
        nv = rng.integers(6, 11)
        ang = np.sort(rng.uniform(0, 2 * np.pi, nv))
        rad = rng.uniform(0.38, 0.5, nv) * G
        poly = np.clip(centre + rad[:, None] * np.stack([np.cos(ang), np.sin(ang)], -1), 0, G)
        zone = Path(poly).contains_points(pts).reshape(G, G)

        excl = np.zeros((G, G), dtype=bool)
        if rng.random() < 0.5:   # protected area
            c = rng.uniform(0, G, 2)
            excl |= (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= (rng.uniform(0.06, 0.12) * G) ** 2
        if rng.random() < 0.5:   # shipping lane
            p0, a = rng.uniform(0, G, 2), rng.uniform(0, np.pi)
            n = np.array([-np.sin(a), np.cos(a)])
            excl |= np.abs((xx - p0[0]) * n[0] + (yy - p0[1]) * n[1]) < 0.5 * rng.uniform(0.05, 0.08) * G

        depth = 15.0 + 35.0 * _smooth(rng, (G, G), G / 5)
        means = np.array([0.20, 0.60, 0.25, 0.20])
        birds = np.empty((N_SPECIES, G, G))
        for s in range(N_SPECIES):
            f = _smooth(rng, (G, G), G / 6) ** 2 + 0.1
            birds[s] = means[s] * f / f.mean()
        gp = G + 2 * pad
        f = _smooth(rng, (gp, gp), gp / 8) + 0.2
        porpoise = 1.0 * f / f.mean()
        hab = np.digitize(_smooth(rng, (G, G), G / 6), [0.45, 0.75])
        habitat = np.array([0.1, 0.4, 0.8])[hab]
        rose = synthetic_rose(rng, cfg.n_directions, cfg.speed_bins)
        inst = build_instance(cfg, turbine_key, n_turbines, zone, excl, depth, birds,
                              porpoise, pad, habitat, rose)
        if inst is not None:
            return inst
    raise RuntimeError("could not generate a feasible instance; reduce n_turbines")
