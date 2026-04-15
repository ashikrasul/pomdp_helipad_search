"""
config.py — helipad_pomdp_v2
Single source of truth. Change values here only.
"""

import math

# ── Grid ──────────────────────────────────────────────────────────────────────
M         = 10
TRUE_L    = 2

# ── Action scales ─────────────────────────────────────────────────────────────
ACTION_LENGTHS = [1, 2, 5, 10]

# ── Observation model ─────────────────────────────────────────────────────────
# Pluggable discrete noise distribution. Must sum to 1.0.
NOISE_DIST = {-1: 0.15, 0: 0.70, +1: 0.15}

# Detection probability d(rho) — half-open intervals [lo, hi)
D_RHO_TABLE = [
    (0.00,  1.00,  0.0),
    (1.00,  1.25,  0.7),
    (1.25,  2.00,  0.5),
    (2.00,  math.inf, 0.3),
]

# False-positive probability f(rho)
FP_RHO_TABLE = [
    (0.00,  1.00,  0.002),
    (1.00,  1.25,  0.001),
    (1.25,  2.00,  0.005),
    (2.00,  math.inf, 0.10),
]

# ── Reward ────────────────────────────────────────────────────────────────────
STEP_COST     = -1.0
DECLARE_BONUS =  500.0
WRONG_PENALTY = -200.0

# ── POMCP planning ────────────────────────────────────────────────────────────
GAMMA     = 0.95
EPSILON        = 0.01   # discount horizon for rollout: stop when gamma^depth < epsilon
MAX_TREE_DEPTH = 10     # hard cap on tree depth — limits memory usage
                        # rollout covers remaining horizon from tree leaves
UCB_C     = 10.0
NUM_SIMS  = 10000

# Pessimistic initialisation for declare actions
DECLARE_V_INIT = -200.0
DECLARE_N_INIT = 1

# ── Belief — rejection sampling ───────────────────────────────────────────────
K_PARTICLES          = 2000   # target particle count
MAX_ATTEMPTS_FACTOR  = 50     # reinvigorate after K * factor attempts per particle
REINVIG_PROB         = 0.1    # probability of reinvigoration vs pure rejection

# ── Preferred actions (domain knowledge) ─────────────────────────────────────
# Toggle: True = use preferred actions (faster convergence, domain knowledge)
#         False = uniform random over all actions (pure POMCP, agnostic)
USE_PREFERRED_ACTIONS = True

# V_init and N_init for preferred vs non-preferred actions (paper Section 5)
# R_hi = best achievable return = correct declare reward
# R_lo = worst return = wrong declare or long search
PREFERRED_V_INIT = 500.0   # R_hi — high initial value for preferred actions
PREFERRED_N_INIT = 10      # acts as if already seen 10 times with high return
OTHER_V_INIT     = -200.0  # R_lo — pessimistic for non-preferred scan actions
OTHER_N_INIT     = 0       # unseen — will be forced explored once by UCB=inf

# Declare actions always initialised pessimistically regardless of preferred set
# (prevents premature declaration before belief concentrates)
DECLARE_V_INIT   = -200.0
DECLARE_N_INIT   = 1

# Belief concentration thresholds for preferred action selection
CONF_DIFFUSE     = 0.15    # below this: prefer wide scans (l=5,10)
CONF_CONVERGING  = 0.40    # below this: prefer windows overlapping MAP region

# ── Real world execution ──────────────────────────────────────────────────────
DECLARE_THRESHOLD = 0.8   # min confidence to allow declaration in real world
MIN_SCANS         = 3     # min real scan steps before declaration allowed
MAX_STEPS         = 40

# ── Derived counts ────────────────────────────────────────────────────────────
def _count_states(m):
    return sum((m - l + 1) ** 2 for l in range(1, m + 1))

def _count_actions(m, lengths):
    return sum((m - l + 1) ** 2 for l in lengths if l <= m)

EXPECTED_N_STATES      = _count_states(M)
EXPECTED_N_SCAN        = _count_actions(M, ACTION_LENGTHS)
EXPECTED_N_ACTIONS     = EXPECTED_N_SCAN * 2   # scan + declare
