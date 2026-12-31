# EcoWakeFormer

Reference implementation of **"Deep Reinforcement Learning-Based Wind Farm Layout Optimization Considering Marine Ecology"** (M. Peng, C. Mao, Y. Zhao, A. Wei).

EcoWakeFormer formulates sequential offshore turbine placement as a constrained Markov decision process. A wake-aware graph Transformer policy is trained with preference-conditioned Lagrangian group relative policy optimization (PC-LGRPO) under species-wise potential biological removal (PBR) limits, so that a single network covers the energy–ecology Pareto front.

This repository is a compact implementation of the method. It contains all components of the framework and runs end to end on procedurally generated sites; the experiment scale is reduced (see [Scope](#scope)).

## Repository structure

| Path | Content | Manuscript |
|---|---|---|
| `ecowake/wake.py` | Gaussian wake deficit, root-sum-square superposition, AEP, frequency-weighted wake coupling Φ | Eq. (1), (2), (9) |
| `ecowake/cost.py` | Depth-dependent foundation cost, MST cable length, annualised cost, LCOE, net annual value | Eq. (3), (7) |
| `ecowake/ecology.py` | Band collision model, pile-driving noise exposure, habitat disturbance, risk index, PBR | Eq. (4)–(6), Table 4 |
| `ecowake/site.py` | Decision grid, exclusion and depth masks, staggered reference grid, instance generator, rigid transformations | Sections III-B, IV-A |
| `ecowake/model.py` | Wake-aware attention bias (WAAB), graph Transformer encoder, ecological cross-attention, pointer head | Eq. (9)–(11) |
| `ecowake/rollout.py` | Batched CMDP rollouts with feasibility mask, multi-start greedy decoding with exact constraint check | Sections III-C, III-E |
| `ecowake/lagrangian.py` | PID Lagrange multipliers (and fixed-gain / penalty variants for ablation) | Eq. (14) |
| `ecowake/trainer.py` | PC-LGRPO: Dirichlet preferences, group-relative advantages over starts × 8 symmetries, clipped surrogate | Eq. (12)–(14) |
| `ecowake/baselines.py` | Staggered reference grid and greedy construction | Section IV |
| `ecowake/metrics.py` | Non-dominated filtering, hypervolume, IGD+, spacing | Section IV-E |
| `scripts/` | Training, evaluation, Pareto front and IEA Wind Task 37 scripts | Section IV |
| `configs/` | `default.yaml` (Table 5 hyperparameters), `quick.yaml` (small CPU run) | Table 5 |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests
```

Python ≥ 3.9 and PyTorch ≥ 2.0 are required. A GPU is recommended for `configs/default.yaml`.

## Usage

Train:

```bash
# small functional run on CPU
python scripts/train.py --config configs/quick.yaml --out runs/quick
# hyperparameters of Table 5
python scripts/train.py --config configs/default.yaml --out runs/default
```

Any configuration entry can be overridden from the command line with `--set key=value`.

Evaluate against the reference grid and greedy baselines on held-out instances (AEP, wake loss, LCOE, net value, risk index R, maximum PBR utilisation ρ_max, feasibility, runtime):

```bash
python scripts/evaluate.py --ckpt runs/default/checkpoint.pt --out results/eval
```

Pareto front from one preference-conditioned policy (hypervolume, IGD+, spacing):

```bash
python scripts/pareto.py --ckpt runs/default/checkpoint.pt --out results/pareto
```

Zero-shot generalisation to larger farms than seen in training (larger grids are set with `site.grid`):

```bash
python scripts/evaluate.py --ckpt runs/default/checkpoint.pt --n 20 24 --out results/scaling
```

Ablations (Table 9) are obtained by retraining with overrides, for example:

```bash
python scripts/train.py --out runs/abl_distance_bias --set model.bias_mode=distance
python scripts/train.py --out runs/abl_no_bias       --set model.bias_mode=none
python scripts/train.py --out runs/abl_no_eco_attn   --set model.eco_attention=false
python scripts/train.py --out runs/abl_penalty       --set train.constraint=penalty
python scripts/train.py --out runs/abl_fixed_gain    --set train.constraint=fixed_gain
python scripts/train.py --out runs/abl_aggregated    --set train.species_wise=false
python scripts/train.py --out runs/abl_no_symmetry   --set train.symmetry=false
python scripts/train.py --out runs/abl_pid_x0.5      --set train.pid.kp=0.06 train.pid.ki=0.004 train.pid.kd=0.025
```

IEA Wind Task 37 case study 1 (simplified Gaussian model, circular boundary, 2D spacing):

```bash
python scripts/iea37_benchmark.py --turbines 16 36 64
# evaluate a layout file from https://github.com/byuflowlab/iea37-wflo-casestudies
python scripts/iea37_benchmark.py --layout iea37-ex16.yaml
```

## Using site data

`ecowake.site.build_instance` assembles a problem instance from rasters resampled to the decision grid: zone and exclusion masks (WDPA/Natura 2000, AIS shipping density), bathymetry (EMODnet), seabird densities (Waggitt et al., 2020), a buffered porpoise density raster, habitat sensitivity (EUSeaMap/MarESA) and a wind rose (ERA5). The data sources are listed in the Data Availability statement of the manuscript; they are not redistributed here.

## Scope

The implementation follows the formulation of the manuscript with the following simplifications, chosen to keep the code short and runnable on a CPU:

- Training and evaluation use procedurally generated sites (random zone polygons, protected areas, shipping lanes, smooth random bathymetry, species density and habitat fields, Weibull wind roses) instead of the North Sea rasters.
- Turbine power and thrust curves are analytic approximations of the IEA 15 MW, V80 and IEA37 3.35 MW turbines.
- Turbines are placed at the centres of decision cells (Δ = 1.5D); the continuous within-cell offset of Eq. (11) is omitted, so the feasibility mask uses d_min directly.
- The site share of PBR is set to the collisions that N turbines would cause at the zone-average density (`site.pbr_fraction`), in place of the population-share allocation of Section IV-A.
- The return is computed once per episode from the final layout, which equals the telescoped sum of the per-step rewards of Eq. (8).
- Baselines are limited to the staggered reference grid and greedy construction; the IEA37 script provides the case-study evaluator with a greedy + SLSQP optimiser.

With these settings, absolute values differ from those reported in the manuscript.

## Citation

```
M. Peng, C. Mao, Y. Zhao, and A. Wei, "Deep reinforcement learning-based wind farm layout
optimization considering marine ecology," manuscript under review.
```

## License

MIT License (see `LICENSE`).
