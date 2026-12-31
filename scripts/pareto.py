"""Energy-ecology Pareto front from a single preference-conditioned policy.

Example:
    python scripts/pareto.py --ckpt runs/default/checkpoint.pt --out results/pareto
"""
import argparse
import json
import os
import sys
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ecowake.baselines import greedy  # noqa: E402
from ecowake.config import resolve_device, site_config  # noqa: E402
from ecowake.metrics import hypervolume_2d, igd_plus, nondominated, normalise, spacing  # noqa: E402
from ecowake.rollout import decode  # noqa: E402
from ecowake.site import generate_instance  # noqa: E402
from ecowake.trainer import load_model  # noqa: E402


def front(points):
    p = np.asarray(points)
    return p[nondominated(p)] if len(p) else p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="results/pareto")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--prefs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = resolve_device(args.device)
    model, cfg = load_model(args.ckpt, device)
    ec = cfg["eval"]
    n = args.n or cfg["n_turbines"][1]
    n_pref = args.prefs or ec["n_preferences"]
    inst = generate_instance(np.random.default_rng(args.seed), site_config(cfg), n, cfg["turbines"][0])
    os.makedirs(args.out, exist_ok=True)

    w = np.linspace(0.0, 1.0, n_pref)
    omegas = np.stack([w, 1.0 - w], 1)
    t0 = time.time()
    res = decode(model, inst, omegas, starts=ec["starts"], device=device)
    t_policy = time.time() - t0
    pol = [(r["value"] / 1e6, -r["risk"]) for r in res if r["feasible"]]

    t0 = time.time()
    w11 = np.linspace(0.0, 1.0, 11)
    gr = []
    for a in w11:
        e = inst.evaluate(greedy(inst, (a, 1.0 - a), respect_pbr=True))
        if e["feasible"]:
            gr.append((e["value"] / 1e6, -e["risk"]))
    t_greedy = time.time() - t0

    pol_f, gr_f = front(pol), front(gr)
    union = np.concatenate([p for p in (pol_f, gr_f) if len(p)], 0)
    ref_front = front(union)
    ideal, nadir = union.max(0), union.min(0)
    stats = {}
    for name, f, t in [("EcoWakeFormer", pol_f, t_policy), ("Greedy weight sweep (11)", gr_f, t_greedy)]:
        if len(f) == 0:
            stats[name] = {"n_nondominated": 0}
            continue
        fm = normalise(f, ideal, nadir)
        stats[name] = {"n_nondominated": int(len(f)), "hv": hypervolume_2d(fm),
                       "igd_plus": igd_plus(fm, normalise(ref_front, ideal, nadir)),
                       "spacing": spacing(fm), "seconds": t}
    with open(os.path.join(args.out, "pareto_metrics.json"), "w") as f:
        json.dump(stats, f, indent=2)
    np.savetxt(os.path.join(args.out, "front_ecowakeformer.csv"), pol_f, delimiter=",",
               header="value_meur,neg_risk", comments="")
    print(json.dumps(stats, indent=2))

    fig, ax = plt.subplots(figsize=(5, 4))
    for name, f, mk in [("EcoWakeFormer", pol_f, "o"), ("Greedy weight sweep", gr_f, "s")]:
        if len(f):
            f = f[np.argsort(f[:, 0])]
            ax.plot(f[:, 0], -f[:, 1], mk + "-", ms=4, label=name)
    ax.set_xlabel("Net annual value V (M EUR/yr)")
    ax.set_ylabel("Ecological risk index R")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "pareto_front.png"), dpi=200)


if __name__ == "__main__":
    main()
