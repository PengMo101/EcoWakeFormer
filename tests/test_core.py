import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ecowake.config import load_config  # noqa: E402
from ecowake.lagrangian import PIDLagrangian  # noqa: E402
from ecowake.metrics import hypervolume_2d, nondominated  # noqa: E402
from ecowake.rollout import build_batch, decode, evaluate_rows, rollout  # noqa: E402
from ecowake.site import SiteConfig, generate_instance, grid_permutation, rose_permutation  # noqa: E402
from ecowake.trainer import build_model  # noqa: E402
from ecowake.turbine import TURBINES  # noqa: E402
from ecowake.wake import GaussianWake, WindRose, aep, incremental_aep, wake_coupling  # noqa: E402


def small_instance(n=6, seed=0):
    return generate_instance(np.random.default_rng(seed), SiteConfig(grid=16), n)


def test_single_turbine_has_no_wake_loss():
    t = TURBINES["iea15"]
    rose = WindRose(np.array([0.0, 90.0]), np.array([8.0]), np.array([[0.5], [0.5]]))
    a, gross = aep(np.zeros((1, 2)), rose, t, GaussianWake(), return_gross=True)
    assert np.isclose(a, gross)


def test_downstream_turbine_loses_energy():
    t = TURBINES["iea15"]
    rose = WindRose(np.array([0.0]), np.array([8.0]), np.array([[1.0]]))
    xy = np.array([[0.0, 0.0], [0.0, -5 * t.diameter]])   # wind from north, second turbine downstream
    a, gross = aep(xy, rose, t, GaussianWake(), return_gross=True)
    assert a < gross


def test_incremental_aep_matches_full_evaluation():
    inst = small_instance()
    placed = inst.coords[inst.ref_cells[:3]]
    cand = inst.coords[inst.ref_cells[3:6]]
    inc = incremental_aep(placed, cand, inst.rose, inst.turbine, inst.wake)
    full = [aep(np.vstack([placed, c[None]]), inst.rose, inst.turbine, inst.wake) for c in cand]
    assert np.allclose(inc, full, rtol=1e-9)


def test_wake_coupling_is_equivariant_under_rigid_transforms():
    inst = small_instance()
    for t in range(8):
        p = grid_permutation(inst.G, t)
        rose_t = WindRose(inst.rose.directions, inst.rose.speeds,
                          inst.rose.freq[rose_permutation(inst.rose.directions, t)])
        phi_t = wake_coupling(inst.coords, rose_t, inst.turbine, inst.wake)
        assert np.allclose(phi_t, inst.phi[np.ix_(p, p)], atol=1e-4)


def test_reference_grid_has_unit_risk():
    inst = small_instance()
    assert np.isclose(inst.evaluate(inst.ref_cells)["risk"], 1.0)


def test_rollout_respects_geometric_constraints():
    torch.manual_seed(0)
    cfg = load_config(None, {"site": {"grid": 16}, "model": {"width": 32, "layers": 1, "heads": 4}})
    inst = small_instance()
    model = build_model(cfg)
    batch = build_batch([inst], np.array([[0.5, 0.5]]), list(range(8)), [[inst.ref_cells[0]]])
    acts, logp, ent, steps, done = rollout(model, batch)
    evals, base = evaluate_rows(batch, acts)
    for e, cells in zip(evals, base):
        cells = cells[cells >= 0]
        assert inst.allowed[cells].all()
        d = np.linalg.norm(inst.coords[cells][:, None] - inst.coords[cells][None], axis=-1)
        assert (d + np.eye(len(cells)) * 1e9).min() >= inst.min_spacing_m - 1e-6
    res = decode(model, inst, [[0.7, 0.3]], starts=2)
    assert len(res) == 1


def test_pid_multiplier_rises_under_violation():
    pid = PIDLagrangian(2)
    for _ in range(10):
        mu = pid.update([1.3, 0.8])
    assert mu[0] > 0 and mu[1] == 0


def test_hypervolume_of_single_point():
    assert np.isclose(hypervolume_2d([[0.1, 0.1]], ref=(1.1, 1.1)), 1.0)
    assert list(nondominated([[1, 1], [0, 0], [2, 0]])) == [0, 2]
