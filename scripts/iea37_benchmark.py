"""IEA Wind Task 37 case study 1: AEP evaluator and layout optimisation baseline.

Implements the simplified Gaussian wake model of the case study (k = 0.0324555, sigma_0 = D/sqrt(8),
CT = 8/9, single wind speed 9.8 m/s, 16 direction bins) with the circular boundary and a minimum
spacing of 2D. Layouts are built by greedy construction on a fine grid and refined with SLSQP.

Examples:
    python scripts/iea37_benchmark.py --turbines 16 36 64
    python scripts/iea37_benchmark.py --layout iea37-ex16.yaml   # evaluate a case-study layout file
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import yaml
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ecowake.turbine import TURBINES  # noqa: E402
from ecowake.wake import GaussianWake, WindRose, aep, incremental_aep  # noqa: E402

RADIUS = {16: 1300.0, 36: 2000.0, 64: 3000.0}
BEST_REPORTED_MWH = {16: 418924.4, 36: 863676.2, 64: 1513311.0}
DIRECTIONS = np.arange(16) * 22.5
PROBABILITY = np.array([0.025, 0.024, 0.029, 0.036, 0.063, 0.065, 0.100, 0.122,
                        0.063, 0.038, 0.039, 0.083, 0.213, 0.046, 0.032, 0.022])


def iea37_setup(windrose_csv=None):
    turbine = TURBINES["iea37"]
    wake = GaussianWake(k_star=0.0324555, epsilon=1.0 / np.sqrt(8.0))
    d, p = DIRECTIONS, PROBABILITY
    if windrose_csv:
        arr = np.loadtxt(windrose_csv, delimiter=",", skiprows=1)
        d, p = arr[:, 0], arr[:, 1]
    rose = WindRose(np.asarray(d, float), np.array([9.8]), np.asarray(p, float)[:, None])
    return turbine, wake, rose


def find_key(node, key):
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for v in node.values():
            r = find_key(v, key)
            if r is not None:
                return r
    elif isinstance(node, list):
        for v in node:
            r = find_key(v, key)
            if r is not None:
                return r
    return None


def greedy_layout(n, radius, turbine, wake, rose, cell):
    g = np.arange(-radius, radius + 1e-9, cell)
    xx, yy = np.meshgrid(g, g)
    cand = np.stack([xx.ravel(), yy.ravel()], 1)
    cand = cand[np.hypot(cand[:, 0], cand[:, 1]) <= radius]
    dmin = 2.0 * turbine.diameter
    mask = np.ones(len(cand), dtype=bool)
    placed = []
    for _ in range(n):
        idx = np.flatnonzero(mask)
        a = incremental_aep(np.array(placed).reshape(-1, 2), cand[idx], rose, turbine, wake)
        # tie-break towards the boundary, which favours spreading the farm
        a = a + 1e-6 * np.hypot(cand[idx, 0], cand[idx, 1])
        c = idx[int(np.argmax(a))]
        placed.append(cand[c])
        mask &= np.hypot(*(cand - cand[c]).T) >= dmin
    return np.array(placed)


def refine(xy, radius, turbine, wake, rose, maxiter):
    n = len(xy)
    dmin2 = (2.0 * turbine.diameter) ** 2
    scale = aep(xy, rose, turbine, wake)
    iu = np.triu_indices(n, 1)

    def obj(z):
        return -aep(z.reshape(n, 2), rose, turbine, wake) / scale

    def cons(z):
        p = z.reshape(n, 2)
        bnd = (radius ** 2 - (p ** 2).sum(1)) / radius ** 2
        d2 = ((p[:, None] - p[None]) ** 2).sum(-1)[iu]
        return np.concatenate([bnd, (d2 - dmin2) / dmin2])

    res = minimize(obj, xy.ravel(), method="SLSQP", constraints=[{"type": "ineq", "fun": cons}],
                   options={"maxiter": maxiter, "ftol": 1e-9})
    z = res.x.reshape(n, 2)
    return z if cons(res.x).min() >= -1e-6 else xy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turbines", type=int, nargs="*", default=[16, 36, 64])
    ap.add_argument("--layout", default=None, help="case-study YAML layout to evaluate")
    ap.add_argument("--windrose", default=None, help="CSV with columns direction,probability")
    ap.add_argument("--cell-D", type=float, default=0.5)
    ap.add_argument("--maxiter", type=int, default=200)
    ap.add_argument("--out", default="results/iea37")
    args = ap.parse_args()
    turbine, wake, rose = iea37_setup(args.windrose)

    if args.layout:
        with open(args.layout) as f:
            doc = yaml.safe_load(f)
        xy = np.stack([np.asarray(find_key(doc, "xc"), float), np.asarray(find_key(doc, "yc"), float)], 1)
        print(f"{args.layout}: {len(xy)} turbines, AEP = {aep(xy, rose, turbine, wake):.2f} MWh")
        return

    os.makedirs(args.out, exist_ok=True)
    summary = {}
    for n in args.turbines:
        r = RADIUS[n]
        t0 = time.time()
        xy0 = greedy_layout(n, r, turbine, wake, rose, args.cell_D * turbine.diameter)
        a0 = aep(xy0, rose, turbine, wake)
        xy = refine(xy0, r, turbine, wake, rose, args.maxiter)
        a = aep(xy, rose, turbine, wake)
        dt = time.time() - t0
        gap = 100.0 * (1.0 - a / BEST_REPORTED_MWH[n])
        summary[n] = {"aep_greedy_mwh": a0, "aep_refined_mwh": a, "gap_to_best_reported_pct": gap,
                      "seconds": dt}
        np.savetxt(os.path.join(args.out, f"layout_{n}.csv"), xy, delimiter=",", header="x,y", comments="")
        print(f"N={n:2d}  greedy {a0 / 1e3:9.2f} GWh  refined {a / 1e3:9.2f} GWh  "
              f"best reported {BEST_REPORTED_MWH[n] / 1e3:9.2f} GWh  gap {gap:5.2f}%  {dt:6.1f}s", flush=True)
    with open(os.path.join(args.out, "iea37_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
