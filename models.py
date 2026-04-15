"""
models.py — helipad_pomdp_v2
Generative model G(s,a) -> (s', o, r, terminal).

Key points:
- G is the black-box simulator used by both POMCP tree and belief update.
- Observation probability is NEVER computed explicitly.
  It is embedded implicitly in obs_model.sample() through sampling frequency.
- Reward: scan -> -1 step cost only.
          declare -> +500 if declared==s else -200.
- terminal=True only for declare actions.
"""

import math
import random

from domain import (HelipadState, SearchAction, HelipadObservation,
                    NULL_OBSERVATION, ALL_ACTIONS, SCAN_ACTIONS, NULL_OBS)
from config import (D_RHO_TABLE, FP_RHO_TABLE, NOISE_DIST,
                    STEP_COST, DECLARE_BONUS, WRONG_PENALTY,
                    ACTION_LENGTHS)


# ── Scale-ratio lookup ────────────────────────────────────────────────────────
#lookup the detection prob and false positive prob from the rho_table based on the hypothetical length of helipad. 

def _lookup_rho(table, rho: float) -> float:
    for lo, hi, val in table:
        if lo <= rho < hi:
            return val
    return table[-1][2]


def d_prob(l_a: int, l_hyp: int) -> float:
    return _lookup_rho(D_RHO_TABLE, l_a / l_hyp)


def fp_prob(l_a: int, l_hyp: int) -> float:
    return _lookup_rho(FP_RHO_TABLE, l_a / l_hyp)



# ── Geometry ──────────────────────────────────────────────────────────────────
#checks if the helipad is inside the query window or not

def is_inside(state: HelipadState, action: SearchAction) -> bool:
    """True iff helipad square is fully inside the query window."""
    row_ok = (action.r_a <= state.r) and \
             (state.r + state.l <= action.r_a + action.l_a)
    col_ok = (action.c_a <= state.c) and \
             (state.c + state.l <= action.c_a + action.l_a)
    return row_ok and col_ok




# ── Discrete noise helpers ────────────────────────────────────────────────────

# this returs -1, 0 or 1 according to assigned probability

def _sample_noise() -> int:
    deltas = list(NOISE_DIST.keys())
    probs  = [NOISE_DIST[d] for d in deltas]
    return random.choices(deltas, weights=probs, k=1)[0]


# ── N_fp formula ──────────────────────────────────────────────────────────────

#number of possible false positive observations for a given query window size l_a.

def _n_fp(l_a: int) -> int:
    """Number of valid discrete (r_obs,c_obs,size_obs) FP triples in window."""
    return l_a * (l_a + 1) * (2 * l_a + 1) // 6


# ── Observation sampling ──────────────────────────────────────────────────────

class HelipadObservationModel:
    """
    Samples o from P(o|s,a). Used inside G(s,a) only.
    Probability is NEVER computed explicitly — only sampling is used.
    """

    def sample(self, state: HelipadState,
               action: SearchAction) -> HelipadObservation:

        # Declare action produces no observation
        if action.sd == 'declare':
            return NULL_OBSERVATION

        inside = is_inside(state, action)
        rho    = action.l_a / state.l
        d      = _lookup_rho(D_RHO_TABLE, rho)
        f      = _lookup_rho(FP_RHO_TABLE, rho)


#Even if we select 70% time we get 0 noise, it adds-up as we are getting this added to r_ob, c_obs and size_obs. 
        if inside:
            if random.random() < d:
                r_obs    = state.r + _sample_noise()
                c_obs    = state.c + _sample_noise()
                size_obs = max(1, state.l + _sample_noise())
                return HelipadObservation(True, r_obs, c_obs, size_obs)
            return NULL_OBSERVATION

# We selected a low number for fp. So most of the cases we'll just get null observations. 

        else:
            if random.random() < f:
                sz    = random.randint(1, action.l_a)
                r_obs = random.randint(action.r_a,
                                       action.r_a + action.l_a - sz)
                c_obs = random.randint(action.c_a,
                                       action.c_a + action.l_a - sz)
                return HelipadObservation(True, r_obs, c_obs, sz)
            return NULL_OBSERVATION



    def probability(self, observation, state, action):
        """
        Explicit likelihood — only used for unit tests / diagnostics.
        NOT used in belief update (which uses rejection sampling).
        """
        if action.sd == 'declare':
            return 1.0

        inside = is_inside(state, action)
        rho    = action.l_a / state.l
        d      = _lookup_rho(D_RHO_TABLE, rho)
        f      = _lookup_rho(FP_RHO_TABLE, rho)

        if not observation.detected:
            return 1.0 - d if inside else 1.0 - f

        if inside:
            from config import NOISE_DIST
            p_r  = NOISE_DIST.get(observation.r_obs    - state.r, 0.0)
            p_c  = NOISE_DIST.get(observation.c_obs    - state.c, 0.0)
            p_sz = NOISE_DIST.get(observation.size_obs - state.l, 0.0)
            return d * p_r * p_c * p_sz
        else:
            n_fp = _n_fp(action.l_a)
            return f / n_fp if n_fp > 0 else 0.0

    def argmax(self, state, action):
        return NULL_OBSERVATION


# ── Generative model G(s,a) ───────────────────────────────────────────────────

_obs_model = HelipadObservationModel()


def generative_step(state:  HelipadState,
                    action: SearchAction):
    """
    G(s, a) → (s', o, r, terminal)

    This is the black-box simulator.
    - scan:    s'=s, o=sampled, r=-1,    terminal=False
    - declare: s'=s, o=NULL,   r=±500, terminal=True
               r = +500 if HelipadState(r_a,c_a,l_a) == state else -200
               (state is the sampled state in simulation,
                true s* in real world — same interface, different caller)
    """
    if action.sd == 'declare':
        declared = HelipadState(action.r_a, action.c_a, action.l_a)
        r        = DECLARE_BONUS if declared == state else WRONG_PENALTY
        return state, NULL_OBSERVATION, r, True

    # scan
    obs = _obs_model.sample(state, action)
    return state, obs, STEP_COST, False


# ── Reward model (for reference — reward comes from generative_step) ──────────

class HelipadRewardModel:
    def sample(self, state, action, next_state) -> float:
        _, _, r, _ = generative_step(state, action)
        return r

    def argmax(self, state, action, next_state):
        return self.sample(state, action, next_state)


# ── Rollout policy ────────────────────────────────────────────────────────────

def rollout_action() -> SearchAction:
    """Uniform random over all 436 actions (scan + declare)."""
    return random.choice(ALL_ACTIONS)
