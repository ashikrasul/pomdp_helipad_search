"""
belief.py — helipad_pomdp_v2
Belief update via rejection sampling (Silver & Veness 2010, Section 3.2).

The belief IS the particle set at the current root node.
No separate external belief object.
No importance weights.
No explicit likelihood computation.

Rejection sampling loop (paper-exact):
    B_{t+1} = []
    while len(B_{t+1}) < K:
        s      ~ Uniform(B_t)
        s', o' = G(s, a_t)
        if o' == o_t:
            B_{t+1}.append(s')
        # else: discard and try again

Reinvigoration (paper Section 3.2):
    When rejection loop stalls, perturb existing particles spatially.
"""

import random
from collections import Counter
from typing import List, Tuple

import numpy as np

from domain  import HelipadState, SearchAction, HelipadObservation, ALL_STATES
from models  import generative_step
from config  import (K_PARTICLES, MAX_ATTEMPTS_FACTOR, REINVIG_PROB, M)


# ── Rejection sampling — paper's exact algorithm ──────────────────────────────

def rejection_sample(
    old_particles: List[HelipadState],
    action:        SearchAction,
    real_obs:      HelipadObservation,
    k:             int = K_PARTICLES,
) -> List[HelipadState]:
    """
    Silver & Veness 2010 Section 3.2 — exact implementation.

    Sample s from B_t, simulate G(s,a), accept if simulated obs matches real obs.
    Repeat until k particles collected.

    Reinvigoration: if max_attempts exceeded without enough acceptances,
    inject a perturbed particle to avoid infinite loops.
    """
    new_particles   = []
    max_attempts    = k * MAX_ATTEMPTS_FACTOR
    attempts        = 0
    total_attempts  = 0

    while len(new_particles) < k:
        # Sample from current belief
        s = random.choice(old_particles)

        # Black-box simulate
        _, o_sim, _, _ = generative_step(s, action)

        total_attempts += 1
        attempts       += 1

        if o_sim == real_obs:
            new_particles.append(s)
            attempts = 0   # reset stall counter on acceptance
        else:
            # Reinvigoration: occasionally add a perturbed particle
            # when we are stalling — prevents infinite loops
            if attempts >= max_attempts:
                s_perturbed = _reinvigorate(old_particles)
                new_particles.append(s_perturbed)
                attempts = 0

    return new_particles


def _reinvigorate(particles: List[HelipadState]) -> HelipadState:
    """
    Perturb a randomly chosen particle spatially.
    l is not perturbed — helipad size is a fixed structural property.
    """
    s     = random.choice(particles)
    delta_r = random.choice([-1, 0, 1])
    delta_c = random.choice([-1, 0, 1])
    r_new = max(0, min(M - s.l, s.r + delta_r))
    c_new = max(0, min(M - s.l, s.c + delta_c))
    return HelipadState(r_new, c_new, s.l)


# ── Preferred action set ─────────────────────────────────────────────────────

def compute_preferred_actions(
    particles: List[HelipadState],
) -> List:
    """
    Compute the preferred action set Ap for the current belief state.
    Called once before each plan() call. The same Ap is used throughout
    all simulations in that planning step — consistent with the paper.

    Returns list of SearchAction objects in Ap.
    Returns empty list if USE_PREFERRED_ACTIONS=False (agnostic mode).

    Three regimes based on belief concentration:

    DIFFUSE (conf < CONF_DIFFUSE):
        Prefer all large-window scan actions (l=5, l=10).
        These cover large regions of the grid and are most likely to
        produce detections that concentrate the belief from scratch.

    CONVERGING (CONF_DIFFUSE ≤ conf < CONF_CONVERGING):
        Prefer scan windows that overlap the MAP state region.
        Multiple sizes included to discriminate nearby hypotheses.
        Also include declare actions for states near the MAP.

    CONCENTRATED (conf ≥ CONF_CONVERGING):
        Prefer declare actions for states near the MAP state.
        Also include tight scan windows around MAP region for refinement.
    """
    from config import (USE_PREFERRED_ACTIONS, CONF_DIFFUSE, CONF_CONVERGING,
                        DECLARE_THRESHOLD, ACTION_LENGTHS)
    from domain import ALL_ACTIONS, SCAN_ACTIONS

    if not USE_PREFERRED_ACTIONS:
        return []   # agnostic mode — caller uses uniform random

    from models import is_inside
    map_state, conf = concentration(particles)

    # ── Diffuse: prefer wide scan actions ─────────────────────────────────────
    if conf < CONF_DIFFUSE:
        preferred = [a for a in SCAN_ACTIONS if a.l_a >= 5]
        return preferred

    # ── Converging: prefer windows overlapping MAP region ─────────────────────
    if conf < CONF_CONVERGING:
        preferred = []
        for a in SCAN_ACTIONS:
            # Include action if its window overlaps the MAP state's bounding box
            # Overlap means: window and helipad share at least one cell
            r_overlap = (a.r_a < map_state.r + map_state.l and
                         a.r_a + a.l_a > map_state.r)
            c_overlap = (a.c_a < map_state.c + map_state.l and
                         a.c_a + a.l_a > map_state.c)
            if r_overlap and c_overlap:
                preferred.append(a)
        # Also add declare actions for the MAP state and size neighbours
        for a in ALL_ACTIONS:
            if a.sd == 'declare':
                if (abs(a.r_a - map_state.r) <= 1 and
                    abs(a.c_a - map_state.c) <= 1 and
                    abs(a.l_a - map_state.l) <= 1):
                    preferred.append(a)
        return preferred if preferred else [a for a in SCAN_ACTIONS if a.l_a >= 5]

    # ── Concentrated: prefer declare actions near MAP ─────────────────────────
    preferred = []
    # Tight scans around MAP region
    for a in SCAN_ACTIONS:
        if (abs(a.r_a - map_state.r) <= 2 and
            abs(a.c_a - map_state.c) <= 2 and
            a.l_a <= max(map_state.l + 1, 2)):
            preferred.append(a)
    # Declare actions for MAP state and immediate neighbours
    for a in ALL_ACTIONS:
        if a.sd == 'declare':
            if (abs(a.r_a - map_state.r) <= 1 and
                abs(a.c_a - map_state.c) <= 1 and
                abs(a.l_a - map_state.l) <= 1):
                preferred.append(a)
    return preferred if preferred else list(ALL_ACTIONS)


# ── Belief query helpers ──────────────────────────────────────────────────────

def concentration(
    particles: List[HelipadState],
) -> Tuple[HelipadState, float]:
    """Return (MAP state, fraction of particles at MAP state)."""
    counts    = Counter(particles)
    map_state, map_count = counts.most_common(1)[0]
    return map_state, map_count / len(particles)


def top_k(
    particles: List[HelipadState],
    k: int = 5,
) -> List[Tuple[HelipadState, float]]:
    """Top-k states by particle count with fractions."""
    counts = Counter(particles)
    total  = len(particles)
    return [(s, cnt / total) for s, cnt in counts.most_common(k)]


def marginal_grid(
    particles: List[HelipadState],
    m: int = None,
) -> np.ndarray:
    """m×m array of marginal belief mass at each (r,c), summed over l."""
    if m is None:
        from config import M as _M
        m = _M
    grid  = np.zeros((m, m), dtype=np.float64)
    total = len(particles)
    for s in particles:
        if 0 <= s.r < m and 0 <= s.c < m:
            grid[s.r, s.c] += 1.0
    return grid / total
