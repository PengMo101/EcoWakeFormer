"""Preference-conditioned Lagrangian GRPO (Section III-E)."""
import csv
import json
import os
import time

import numpy as np
import torch

from .config import resolve_device, site_config
from .lagrangian import make_controller
from .model import EcoWakeFormer
from .rollout import N_TRANSFORMS, build_batch, ctx_dim, evaluate_rows, rollout, spread_starts
from .site import N_RASTER, N_SPECIES, generate_instance


def build_model(cfg):
    sc = site_config(cfg)
    return EcoWakeFormer(N_RASTER, ctx_dim(sc.n_directions), sc.grid, **cfg["model"])


def group_advantages(returns, group):
    r = returns.reshape(-1, group)
    return ((r - r.mean(1, keepdims=True)) / (r.std(1, keepdims=True) + 1e-8)).reshape(-1)


def train(cfg, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    tc = cfg["train"]
    device = resolve_device(cfg["device"])
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    sc = site_config(cfg)

    model = build_model(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"])
    n_cons = N_SPECIES if tc["species_wise"] else 1
    ctrl = make_controller(tc["constraint"], n_cons, tc)
    transforms = list(range(N_TRANSFORMS))[:tc["transforms"]] if tc["symmetry"] else [0]
    group = tc["starts"] * len(transforms)

    log_path = os.path.join(out_dir, "train_log.csv")
    fields = ["update", "n", "mean_value_ratio", "mean_risk", "mean_rho_max", "feasible_rate",
              "failed_rate", "loss", "seconds"] + [f"mu_{s}" for s in range(n_cons)]
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    for it in range(1, tc["updates"] + 1):
        t0 = time.time()
        n = int(rng.integers(cfg["n_turbines"][0], cfg["n_turbines"][1] + 1))
        insts = [generate_instance(rng, sc, n, str(rng.choice(cfg["turbines"])))
                 for _ in range(tc["instances_per_update"])]
        omegas = rng.dirichlet(tc["dirichlet"], size=len(insts))
        starts = [spread_starts(i, tc["starts"], rng) for i in insts]
        batch = build_batch(insts, omegas, transforms, starts, device)

        model.train()
        actions, logp_old, ent, steps, complete = rollout(model, batch)
        evals, _ = evaluate_rows(batch, actions)
        scalar = np.array([e["scalar"] for e in evals])
        util = np.stack([e["util"] for e in evals])
        if tc["species_wise"]:
            g = util
        else:
            pbr_rows = np.stack([batch.instances[k].pbr for k in batch.inst_id])
            g = (util * pbr_rows).sum(1, keepdims=True) / pbr_rows.sum(1, keepdims=True)
        ok = complete.cpu().numpy()
        ret = scalar - (g * ctrl.mu).sum(1)
        ret_g = ret.reshape(-1, group)
        ok_g = ok.reshape(-1, group)
        floor = np.where(ok_g, ret_g, np.inf).min(1, keepdims=True)
        ret = np.where(ok_g, ret_g, np.where(np.isfinite(floor), floor, ret_g)).reshape(-1)
        adv = torch.as_tensor(group_advantages(ret, group), dtype=torch.float32, device=device)

        logp_old_d = logp_old.detach()
        stepf = steps.float()
        loss_val = 0.0
        for epoch in range(tc["ppo_epochs"]):
            if epoch > 0:
                _, logp, ent, _, _ = rollout(model, batch, actions=actions)
            else:
                logp = logp_old
            ratio = torch.exp(logp - logp_old_d)
            a = adv.unsqueeze(1)
            surr = torch.minimum(ratio * a, ratio.clamp(1 - tc["clip"], 1 + tc["clip"]) * a)
            denom = stepf.sum().clamp(min=1.0)
            loss = -((surr + tc["entropy"] * ent) * stepf).sum() / denom
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            loss_val = float(loss.detach())

        ctrl.update(g[ok].mean(0) if ok.any() else g.mean(0))

        if it % tc["log_every"] == 0 or it == 1:
            vr = np.mean([e["value"] / batch.instances[k].v_ref for e, k in zip(evals, batch.inst_id)])
            row = [it, n, vr, np.mean([e["risk"] for e in evals]),
                   np.mean([e["rho_max"] for e in evals]), np.mean([e["feasible"] for e in evals]),
                   1.0 - ok.mean(), loss_val, time.time() - t0] + list(ctrl.mu)
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow(row)
            print(f"update {it:5d}  N={n:3d}  V/Vref={vr:.3f}  R={row[3]:.3f}  "
                  f"rho_max={row[4]:.3f}  feasible={row[5]:.2f}  mu={np.round(ctrl.mu, 3)}  "
                  f"{row[8]:.1f}s", flush=True)
        if it % tc["save_every"] == 0 or it == tc["updates"]:
            torch.save({"model": model.state_dict(), "config": cfg, "update": it,
                        "mu": ctrl.mu}, os.path.join(out_dir, "checkpoint.pt"))
    return model


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck["config"]
