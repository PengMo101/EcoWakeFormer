"""Configuration loading."""
import copy

import yaml

from .site import SiteConfig

DEFAULTS = {
    "seed": 0,
    "device": "auto",
    "site": {},
    "turbines": ["iea15"],
    "n_turbines": [8, 14],
    "model": {"width": 128, "layers": 4, "heads": 8, "patch": 4, "logit_clip": 10.0,
              "bias_mode": "wake", "eco_attention": True, "phi_scale": 10.0},
    "train": {"updates": 2000, "instances_per_update": 32, "starts": 8, "transforms": 8,
              "lr": 1.0e-4, "clip": 0.2, "entropy": 0.01, "ppo_epochs": 2, "grad_clip": 1.0,
              "dirichlet": [1.0, 1.0], "constraint": "pid", "species_wise": True,
              "symmetry": True, "log_every": 10, "save_every": 100,
              "pid": {"kp": 0.12, "ki": 0.008, "kd": 0.05, "integral_max": 25.0, "ema": 0.9}},
    "eval": {"omega_ref": [0.7, 0.3], "starts": 8, "n_instances": 10, "n_preferences": 101},
}


def _merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path=None, overrides=None):
    cfg = DEFAULTS
    if path:
        with open(path) as f:
            cfg = _merge(cfg, yaml.safe_load(f))
    return _merge(cfg, overrides)


def site_config(cfg) -> SiteConfig:
    return SiteConfig(**cfg["site"])


def resolve_device(name):
    import torch
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name
