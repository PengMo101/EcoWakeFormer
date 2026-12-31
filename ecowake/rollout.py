"""Batched sequential construction (CMDP of Section III-C) and decoding."""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch

from .site import N_SPECIES, Instance, grid_permutation, rose_permutation

N_TRANSFORMS = 8


def ctx_dim(n_directions: int) -> int:
    return 2 + 1 + 2 + N_SPECIES + n_directions


@dataclass
class Batch:
    instances: List[Instance]
    inst_id: np.ndarray        # (R,) index into instances
    perm: torch.Tensor         # (R, C) transformed cell -> base cell
    feat: torch.Tensor         # (R, C, F)
    raster: torch.Tensor       # (R, F, G, G)
    phi: torch.Tensor          # (R, C, C) in the transformed frame
    dist: torch.Tensor         # (C, C) in rotor diameters
    spacing: float             # minimum spacing in rotor diameters
    mask0: torch.Tensor        # (R, C)
    util_cell: torch.Tensor    # (R, S, C) PBR utilisation of one turbine at each cell
    rose: torch.Tensor         # (R, K) energy rose in the transformed frame
    turb: torch.Tensor         # (R, 2) D / 240 m and P_r / 15 MW
    omega: torch.Tensor        # (R, 2)
    start: Optional[torch.Tensor]
    n_turbines: int

    @property
    def size(self):
        return self.feat.shape[0]


def build_batch(instances, omegas, transforms, starts=None, device="cpu"):
    """One row per (instance, start, transform); rows of an instance are contiguous.

    omegas: (I, 2); transforms: list of transform ids; starts: list (per instance) of base cells.
    """
    G = instances[0].G
    n = instances[0].n_turbines
    assert all(i.n_turbines == n and i.G == G for i in instances)
    iy, ix = np.divmod(np.arange(G * G), G)
    xy = np.stack([ix, iy], -1).astype(np.float32)
    coords = (2.0 * (xy + 0.5) / G - 1.0)
    cell_D = instances[0].cell_m / instances[0].turbine.diameter
    dist = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)) * cell_D

    rows = dict(inst=[], perm=[], feat=[], raster=[], phi=[], mask=[], util=[], rose=[],
                turb=[], omega=[], start=[])
    for i, inst in enumerate(instances):
        flat = inst.raster.reshape(inst.raster.shape[0], -1)
        util = inst.collision / inst.pbr[:, None]
        er = inst.rose.energy_rose()
        st = starts[i] if starts is not None else [None]
        for s in st:
            for t in transforms:
                p = grid_permutation(G, t)
                inv = np.argsort(p)
                f = flat[:, p]
                rows["inst"].append(i)
                rows["perm"].append(p)
                rows["feat"].append(np.concatenate([f.T, coords], 1))
                rows["raster"].append(f.reshape(-1, G, G))
                rows["phi"].append(inst.phi[np.ix_(p, p)])
                rows["mask"].append(inst.allowed[p])
                rows["util"].append(util[:, p])
                rows["rose"].append(er[rose_permutation(inst.rose.directions, t)])
                rows["turb"].append([inst.turbine.diameter / 240.0, inst.turbine.rated_power / 15.0])
                rows["omega"].append(omegas[i])
                rows["start"].append(-1 if s is None else inv[s])

    def tt(x, dtype=torch.float32):
        return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)

    return Batch(
        instances=instances, inst_id=np.array(rows["inst"]),
        perm=tt(rows["perm"], torch.long), feat=tt(rows["feat"]), raster=tt(rows["raster"]),
        phi=tt(rows["phi"]), dist=tt(dist), spacing=instances[0].min_spacing_m / instances[0].turbine.diameter,
        mask0=tt(rows["mask"], torch.bool), util_cell=tt(rows["util"]), rose=tt(rows["rose"]),
        turb=tt(rows["turb"]), omega=tt(rows["omega"]),
        start=None if starts is None else tt(rows["start"], torch.long), n_turbines=n)


def rollout(model, batch: Batch, actions=None, greedy=False):
    """Construct layouts turbine by turbine.

    Returns actions (R, N) in the transformed frame (-1 where no turbine was placed), log-probs
    and entropies (R, N), a step-validity mask (R, N) and a completion flag (R,).
    """
    r, n = batch.size, batch.n_turbines
    dev = batch.feat.device
    static = model.encode_static(batch.feat, batch.raster)
    mask = batch.mask0.clone()
    placed = torch.zeros(r, 0, dtype=torch.long, device=dev)
    pvalid = torch.zeros(r, 0, dtype=torch.bool, device=dev)
    util = torch.zeros(r, N_SPECIES, device=dev)
    alive = torch.ones(r, dtype=torch.bool, device=dev)
    rows = torch.arange(r, device=dev)
    acts, logps, ents, steps = [], [], [], []
    for t in range(n):
        alive = alive & mask.any(1)
        forced = batch.start is not None and t == 0
        if forced:
            a = batch.start.clone()
            lp = torch.zeros(r, device=dev)
            en = torch.zeros(r, device=dev)
        else:
            ctx = torch.cat([batch.omega, torch.full((r, 1), (n - t) / n, device=dev),
                             batch.turb, util, batch.rose], 1)
            logits = model(static, batch.phi, batch.dist, placed, pvalid, ctx, mask)
            dist = torch.distributions.Categorical(logits=logits)
            if actions is not None:
                a = actions[:, t].clamp(min=0)
            elif greedy:
                a = logits.argmax(1)
            else:
                a = dist.sample()
            lp, en = dist.log_prob(a), dist.entropy()
        a = torch.where(alive, a, torch.zeros_like(a))
        acts.append(torch.where(alive, a, torch.full_like(a, -1)))
        logps.append(lp)
        ents.append(en)
        steps.append(alive & (not forced))
        placed = torch.cat([placed, a.unsqueeze(1)], 1)
        pvalid = torch.cat([pvalid, alive.unsqueeze(1)], 1)
        far = batch.dist[a] >= batch.spacing - 1e-6
        mask = torch.where(alive.unsqueeze(1), mask & far, mask)
        mask[rows, a] = mask[rows, a] & ~alive
        util = util + batch.util_cell[rows, :, a] * alive.unsqueeze(1)
    return (torch.stack(acts, 1), torch.stack(logps, 1), torch.stack(ents, 1),
            torch.stack(steps, 1), alive)


def to_base(batch: Batch, actions: torch.Tensor) -> np.ndarray:
    a = actions.cpu()
    base = torch.gather(batch.perm.cpu(), 1, a.clamp(min=0))
    return torch.where(a >= 0, base, torch.full_like(base, -1)).numpy()


def evaluate_rows(batch: Batch, actions: torch.Tensor):
    base = to_base(batch, actions)
    om = batch.omega.cpu().numpy()
    return [batch.instances[batch.inst_id[i]].evaluate(base[i], om[i]) for i in range(batch.size)], base


def spread_starts(inst: Instance, k: int, rng=None):
    """k admissible start cells chosen by farthest-point sampling."""
    cand = np.flatnonzero(inst.allowed)
    xy = inst.coords[cand]
    first = cand[np.argmin(((xy - xy.mean(0)) ** 2).sum(1))] if rng is None else rng.choice(cand)
    chosen = [first]
    d = np.linalg.norm(xy - inst.coords[first], axis=1)
    while len(chosen) < min(k, len(cand)):
        j = int(d.argmax())
        chosen.append(cand[j])
        d = np.minimum(d, np.linalg.norm(xy - xy[j], axis=1))
    return chosen


@torch.no_grad()
def decode(model, inst: Instance, omegas, starts=8, transforms=range(N_TRANSFORMS),
           chunk=64, device="cpu"):
    """Greedy multi-start decoding with exact feasibility check (Section III-E).

    For each preference, the feasible layout with the best scalarised objective is returned;
    if none is feasible, the layout with the smallest max PBR utilisation is returned and flagged.
    """
    model.eval()
    st = spread_starts(inst, starts)
    omegas = np.atleast_2d(np.asarray(omegas, dtype=float))
    per_pref = len(st) * len(list(transforms))
    prefs_per_chunk = max(1, chunk // per_pref)
    results = []
    for p0 in range(0, len(omegas), prefs_per_chunk):
        om = omegas[p0:p0 + prefs_per_chunk]
        batch = build_batch([inst] * len(om), om, list(transforms), [st] * len(om), device)
        acts = rollout(model, batch, greedy=True)[0]
        evals, base = evaluate_rows(batch, acts)
        for j in range(len(om)):
            idx = range(j * per_pref, (j + 1) * per_pref)
            feas = [i for i in idx if evals[i]["feasible"]]
            if feas:
                best = max(feas, key=lambda i: evals[i]["scalar"])
            else:
                best = min(idx, key=lambda i: (not evals[i]["complete"], evals[i]["rho_max"]))
            res = dict(evals[best])
            res.update(cells=base[best][base[best] >= 0], omega=om[j],
                       n_feasible_decodes=len(feas), flagged=not feas)
            results.append(res)
    return results
