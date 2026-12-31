"""Train an EcoWakeFormer policy with PC-LGRPO.

Example:
    python scripts/train.py --config configs/default.yaml --out runs/default
    python scripts/train.py --config configs/default.yaml --out runs/no_waab --set model.bias_mode=distance
"""
import argparse
import os
import sys

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ecowake.config import load_config  # noqa: E402
from ecowake.trainer import train  # noqa: E402


def parse_overrides(items):
    out = {}
    for item in items or []:
        key, value = item.split("=", 1)
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="runs/default")
    ap.add_argument("--set", nargs="*", default=[], help="overrides such as train.updates=100")
    args = ap.parse_args()
    cfg = load_config(args.config, parse_overrides(args.set))
    train(cfg, args.out)


if __name__ == "__main__":
    main()
