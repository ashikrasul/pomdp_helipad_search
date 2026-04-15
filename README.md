# Helipad Search POMDP — Toy Example

A discrete POMDP toy example for UAV helipad detection, implemented using
POMCP (Silver & Veness, 2010). Built as a stepping stone toward the full
Beta-Bernoulli online observation model described in the RA-L paper.

## Files

| File | Purpose |
|------|---------|
| `config.py` | All parameters — change here only |
| `domain.py` | State, Action, Observation classes |
| `models.py` | Generative model G(s,a) |
| `belief.py` | Rejection sampling belief update |
| `environment.py` | True world (holds true state s*) |
| `pomcp.py` | POMCP tree search |
| `simulation.py` | Outer execution loop |
| `visualizer.py` | 4-panel plots |
| `run.py` | Single-run entry point with visualisation |
| `experiment.py` | Batch experiment runner |

## Install

```bash
pip install numpy matplotlib
```

## Run a single episode

```bash
# Default: true helipad at (3,6), size=2, seed=42, preferred actions ON
python run.py

# Custom true state
python run.py --r 5 --c 4 --l 2

# Different seed
python run.py --seed 7

# Save plots with custom prefix
python run.py --seed 42 --prefix my_run
```

## Run batch experiments

```bash
# 10 seeds, preferred actions ON (default)
python experiment.py

# 10 seeds, agnostic mode (no preferred actions)
python experiment.py --no_preferred

# Compare both modes on same 10 seeds
python experiment.py --compare --seeds 10

# 20 seeds starting from seed 100, different true state
python experiment.py --seeds 20 --seed_start 100 --r 5 --c 4 --l 2

# Save summary plots
python experiment.py --seeds 10 --plots --prefix my_exp

# Single seed with verbose step output
python experiment.py --seeds 1 --seed_start 42 --verbose
```

## Key parameters (config.py)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `M` | 10 | Grid size (M×M) |
| `TRUE_L` | 2 | True helipad side-length |
| `ACTION_LENGTHS` | [1,2,5,10] | Query window scales |
| `USE_PREFERRED_ACTIONS` | True | Toggle preferred actions |
| `NUM_SIMS` | 5000 | POMCP simulations per step |
| `K_PARTICLES` | 2000 | Belief particle count |
| `DECLARE_THRESHOLD` | 0.6 | Min confidence for declaration |
| `MIN_SCANS` | 3 | Min scans before declare allowed |
| `MAX_STEPS` | 40 | Max episode length |
| `NOISE_DIST` | {-1:0.15, 0:0.70, +1:0.15} | Discrete obs noise |
| `GAMMA` | 0.95 | Discount factor |
| `EPSILON` | 0.01 | Discount horizon threshold |

## Problem formulation

**State:** s = (r, c, l) — helipad bottom-left corner and size. |S|=385 for M=10.

**Action:** a = (r_a, c_a, l_a, sd) where sd ∈ {scan, declare}. |A|=436.

**Observation:** o = (detected, r_obs, c_obs, size_obs) — all integers.
Noise sampled from NOISE_DIST. Scale-dependent d(ρ) and f(ρ) tables.

**Reward:** scan → -1, declare → +500 (correct) or -200 (wrong).

**Belief:** rejection sampling — paper's exact algorithm.
No importance weights. No explicit likelihoods during belief update.

**Planning:** POMCP with discount horizon γ^depth < ε.
Preferred actions: diffuse→wide scans, converging→MAP region, concentrated→declare.
