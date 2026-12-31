"""Compare a trained policy with the reference grid and greedy baselines on held-out instances.

Example:
    python scripts/evaluate.py --ckpt runs/default/checkpoint.pt --out results/eval
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ecowake.baselines import greedy, reference_grid  # noqa: E402
from ecowake.config import resolve_device, site_config  # noqa: E402
from ecowake.rollout import decode  # noqa: E402
from ecowake.site import generate_instance  # noqa: E402
from ecowake.trainer import load_model  # noqa: E402

FIELDS = ["instance", "n", "method", "aep_gwh", "wake_loss", "lcoe", "value_meur", "risk",
          "rho_max", "feasible", "seconds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--n-instances", type=int, default=None)
    ap.add_argument("--n", type=int, nargs="*", default=None, help="turbine counts to test")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = resolve_device(args.device)
    model, cfg = load_model(args.ckpt, device)
    sc = site_config(cfg)
    ec = cfg["eval"]
    omega = tuple(ec["omega_ref"])
    n_inst = args.n_instances or ec["n_instances"]
    counts = args.n or [cfg["n_turbines"][1]]
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for n in counts:
        for k in range(n_inst):
            inst = generate_instance(rng, sc, n, cfg["turbines"][0])
            methods = {
                "Reference grid": lambda: reference_grid(inst),
                "Greedy (unconstrained)": lambda: greedy(inst, (1.0, 0.0), respect_pbr=False),
                "Greedy (PBR-aware)": lambda: greedy(inst, omega, respect_pbr=True),
                "EcoWakeFormer": lambda: decode(model, inst, [omega], starts=ec["starts"],
                                                device=device)[0]["cells"],
            }
            for name, fn in methods.items():
                t0 = time.time()
                cells = fn()
                dt = time.time() - t0
                e = inst.evaluate(cells, omega)
                rows.append(dict(instance=k, n=n, method=name, aep_gwh=e["aep"] / 1e3,
                                 wake_loss=e["wake_loss"], lcoe=e["lcoe"], value_meur=e["value"] / 1e6,
                                 risk=e["risk"], rho_max=e["rho_max"], feasible=int(e["feasible"]),
                                 seconds=dt))
            print(f"N={n} instance {k} done", flush=True)

    with open(os.path.join(args.out, "per_instance.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)

    summary = {}
    for name in dict.fromkeys(r["method"] for r in rows):
        sub = [r for r in rows if r["method"] == name]
        summary[name] = {k: float(np.mean([r[k] for r in sub])) for k in FIELDS[3:]}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n{'method':26s} {'AEP(GWh)':>9s} {'LCOE':>7s} {'V(MEUR)':>8s} {'R':>6s} "
          f"{'rho_max':>8s} {'feasible':>8s} {'time(s)':>8s}")
    for name, s in summary.items():
        print(f"{name:26s} {s['aep_gwh']:9.1f} {s['lcoe']:7.2f} {s['value_meur']:8.2f} "
              f"{s['risk']:6.3f} {s['rho_max']:8.3f} {s['feasible']:8.2f} {s['seconds']:8.2f}")


if __name__ == "__main__":
    main()
