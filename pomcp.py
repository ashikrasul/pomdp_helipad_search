"""
pomcp.py — helipad_pomdp_v2
POMCP — Silver & Veness 2010, Algorithm 1.

Preferred actions (paper Section 5):
    When USE_PREFERRED_ACTIONS=True, each planning step computes a
    preferred set Ap and passes it to plan(). Node initialisation and
    rollout policy both use Ap.

    preferred:     V=R_hi=+500, N=10   (high prior, already "seen" 10 times)
    non-preferred: V=R_lo=-200, N=0    (pessimistic, forced explore once)
    declare:       V=-200, N=1         (always pessimistic regardless of Ap)

    When USE_PREFERRED_ACTIONS=False, all scan actions get V=0, N=0
    and rollout is uniform over all 436 actions.
"""

import math
import random
from typing import Dict, List, Tuple, Set

from domain  import (HelipadState, SearchAction, HelipadObservation,
                     ALL_ACTIONS, SCAN_ACTIONS, NULL_OBSERVATION)
from models  import generative_step
from config  import (GAMMA, EPSILON, MAX_TREE_DEPTH, UCB_C,
                     PREFERRED_V_INIT, PREFERRED_N_INIT,
                     OTHER_V_INIT,     OTHER_N_INIT,
                     DECLARE_V_INIT,   DECLARE_N_INIT,
                     USE_PREFERRED_ACTIONS)


# ── Key helpers ───────────────────────────────────────────────────────────────

def _action_key(a: SearchAction) -> tuple:
    return (a.r_a, a.c_a, a.l_a, a.sd)

def _obs_key(o: HelipadObservation) -> tuple:
    if not o.detected:
        return (False,)
    return (True, o.r_obs, o.c_obs, o.size_obs)

_KEY_TO_ACTION = {_action_key(a): a for a in ALL_ACTIONS} # lists keys and actions as a disctionry 
_ALL_KEYS      = [_action_key(a) for a in ALL_ACTIONS] # Lists all keys for sampling
_SCAN_KEYS     = [_action_key(a) for a in SCAN_ACTIONS] # lists all scan keys 


# ── Tree node ─────────────────────────────────────────────────────────────────

class TreeNode:
    """
    T(h) = { N(h), V(h), B(h) }
    q_values[ak]       : V(ha)
    n_action[ak]       : N(ha)
    children[ak][ok]   : child TreeNode
    particles          : B(h) — states that reached this history
    n_visits           : N(h)
    """
    __slots__ = ("n_visits", "q_values", "n_action", "children", "particles")

    def __init__(self):
        self.n_visits  : int                                   = 0
        self.q_values  : Dict[tuple, float]                    = {}
        self.n_action  : Dict[tuple, int]                      = {}
        self.children  : Dict[tuple, Dict[tuple, "TreeNode"]]  = {}
        self.particles : List[HelipadState]                    = []

    def is_leaf(self) -> bool:
        return len(self.q_values) == 0



    def best_action(self) -> SearchAction:
        """Greedy best action by Q-value — for real-world execution."""
        best_key = max(self.q_values, key=lambda k: self.q_values[k])
        return _KEY_TO_ACTION[best_key]

    def best_scan_action(self) -> SearchAction:
        """Best scan-only action — used when declaration is overridden."""
        scan_keys = [k for k in self.q_values if k[3] == 'scan']
        if not scan_keys:
            return random.choice(SCAN_ACTIONS)
        best_key = max(scan_keys, key=lambda k: self.q_values[k])
        return _KEY_TO_ACTION[best_key]



    def ucb_action(self) -> SearchAction:
        """
        UCB1 action selection.
        N=0 actions → UCB=+inf, selected first in random order.
        """
        unvisited = [k for k in _ALL_KEYS
                     if self.n_action.get(k, 0) == 0]
        if unvisited:
            return _KEY_TO_ACTION[random.choice(unvisited)]

        log_n    = math.log(self.n_visits) if self.n_visits > 0 else 0.0
        best_key = max(
            _ALL_KEYS,
            key=lambda k: (self.q_values.get(k, DECLARE_V_INIT)
                           + UCB_C * math.sqrt(
                               log_n / max(self.n_action.get(k, 1), 1)))
        )
        return _KEY_TO_ACTION[best_key]

    def _init_actions(self, preferred_keys: Set[tuple]) -> None:
        """
        Initialise all 436 actions on first leaf expansion.

        Preferred actions (if USE_PREFERRED_ACTIONS):
            scan:    V=R_hi=+500, N=10
            declare: V=-200, N=1    (declare always pessimistic)

        Non-preferred / agnostic mode:
            scan:    V=0, N=0       (paper default, no domain knowledge)
            declare: V=-200, N=1
        """
        for ak in _ALL_KEYS:
            a = _KEY_TO_ACTION[ak]
            self.children[ak] = {}

            if a.sd == 'declare':
                if USE_PREFERRED_ACTIONS and ak in preferred_keys:
                    # Preferred declare: high init so UCB explores it
                    self.q_values[ak] = PREFERRED_V_INIT
                    self.n_action[ak] = PREFERRED_N_INIT
                else:
                    # Non-preferred declare: pessimistic
                    self.q_values[ak] = DECLARE_V_INIT
                    self.n_action[ak] = DECLARE_N_INIT # this value is assigned to 1 because we don't want this to get selected by UCB

            elif USE_PREFERRED_ACTIONS and ak in preferred_keys:
                self.q_values[ak] = PREFERRED_V_INIT
                self.n_action[ak] = PREFERRED_N_INIT

            else:
                # Non-preferred or agnostic: V=0, N=0
                self.q_values[ak] = OTHER_V_INIT if USE_PREFERRED_ACTIONS else 0.0
                self.n_action[ak] = OTHER_N_INIT


# ── Rollout ───────────────────────────────────────────────────────────────────

def _rollout(
    state:          HelipadState,
    depth:          int,
    preferred_keys: Set[tuple],
) -> float:
    """
    Iterative rollout until discount horizon (avoids Python recursion overhead).

    Rollout policy:
        USE_PREFERRED_ACTIONS=True:  uniform from preferred set Ap
        USE_PREFERRED_ACTIONS=False: uniform from ALL_ACTIONS (436)

    Declare actions terminate immediately with ±500/-200 vs sampled state.
    """
    # Pre-build action pool once
    if USE_PREFERRED_ACTIONS and preferred_keys:
        action_pool = [_KEY_TO_ACTION[k] for k in preferred_keys]
    else:
        action_pool = ALL_ACTIONS

    total_r  = 0.0
    discount = 1.0

    while GAMMA ** depth >= EPSILON:
        action                       = random.choice(action_pool)
        next_state, obs, r, terminal = generative_step(state, action)
        total_r  += discount * r
        discount *= GAMMA
        depth    += 1

        if terminal:
            break

        state = next_state

    return total_r


# ── Simulate ──────────────────────────────────────────────────────────────────

def _simulate(
    node:           TreeNode,
    state:          HelipadState,
    depth:          int,
    preferred_keys: Set[tuple],
) -> float:
    """
    One POMCP simulation — Algorithm 1, Silver & Veness 2010.
    preferred_keys passed through to node initialisation and rollout.
    """
    # ── Tree depth cap ────────────────────────────────────────────────────────
    if depth >= MAX_TREE_DEPTH:
        return _rollout(state, 0, preferred_keys)

    # ── Leaf: initialise all actions, run rollout ─────────────────────────────
    if node.is_leaf():
        node._init_actions(preferred_keys)
        node.particles.append(state)
        return _rollout(state, depth, preferred_keys)

    # ── UCB action selection ──────────────────────────────────────────────────
    action                       = node.ucb_action()
    ak                           = _action_key(action)
    next_state, obs, r, terminal = generative_step(state, action)

    node.particles.append(state)

    # ── Terminal (declare) ────────────────────────────────────────────────────
    if terminal:
        node.n_visits     += 1
        node.n_action[ak] += 1
        node.q_values[ak] += (r - node.q_values[ak]) / node.n_action[ak]
        return r

    # ── Recurse into child ────────────────────────────────────────────────────
    ok = _obs_key(obs)
    if ok not in node.children[ak]:
        node.children[ak][ok] = TreeNode()
    child  = node.children[ak][ok]

    future = _simulate(child, next_state, depth + 1, preferred_keys)
    G      = r + GAMMA * future

    node.n_visits     += 1
    node.n_action[ak] += 1
    node.q_values[ak] += (G - node.q_values[ak]) / node.n_action[ak]

    return G


# ── Public API ────────────────────────────────────────────────────────────────

def plan(
    root:           TreeNode,
    num_sims:       int,
    preferred_set:  List[SearchAction] = None,
) -> SearchAction:
    """
    Run num_sims simulations from root.
    Start states sampled from root.particles (current belief).

    preferred_set: list of preferred SearchAction objects (from compute_preferred_actions).
                   None or empty → agnostic mode (uniform random).
    """
    if not root.particles:
        raise ValueError("root.particles is empty — inject belief before planning")

    # Convert preferred_set to a set of keys for O(1) lookup
    preferred_keys: Set[tuple] = set()
    if preferred_set:
        preferred_keys = {_action_key(a) for a in preferred_set}

    for _ in range(num_sims):
        state = random.choice(root.particles)
        _simulate(root, state, depth=0, preferred_keys=preferred_keys)

    return root.best_action()


def update_tree(
    root:   TreeNode,
    action: SearchAction,
    obs:    HelipadObservation,
) -> TreeNode:
    """
    Prune tree to T(h·a·o). Returns child if exists, else fresh node.
    Caller injects updated belief into new_root.particles.
    """
    ak = _action_key(action)
    ok = _obs_key(obs)

    if ak in root.children and ok in root.children[ak]:
        new_root           = root.children[ak][ok]
        new_root.particles = []   # fresh belief injected by caller
        return new_root

    return TreeNode()


def q_table(root: TreeNode) -> List[Tuple[SearchAction, float, int]]:
    """[(action, Q-value, visit-count)] sorted by Q descending."""
    rows = [
        (_KEY_TO_ACTION[ak], q, root.n_action.get(ak, 0))
        for ak, q in root.q_values.items()
    ]
    rows.sort(key=lambda x: x[1], reverse=True)
    return rows
