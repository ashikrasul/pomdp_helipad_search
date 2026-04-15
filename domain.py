"""
gets all possible states, action and scan action possible. 

domain.py — helipad_pomdp_v2
State, Action, Observation classes and pre-computed spaces.

Action: a = (r_a, c_a, l_a, sd)
    sd = 'scan'    — query the detector on window (r_a,c_a,l_a)
    sd = 'declare' — assert helipad is at (r_a,c_a,l_a), episode ends

Observation: o = (detected, r_obs, c_obs, size_obs) — all integers
    NULL_OBS = -1 when detected=False or sd=declare
"""

from config import M, ACTION_LENGTHS, EXPECTED_N_STATES, EXPECTED_N_ACTIONS, EXPECTED_N_SCAN

NULL_OBS = -1


# ── State ─────────────────────────────────────────────────────────────────────

class HelipadState:
    def __init__(self, r: int, c: int, l: int):
        self.r = r
        self.c = c
        self.l = l

    def __hash__(self):
        return hash((self.r, self.c, self.l))

    def __eq__(self, other):
        if not isinstance(other, HelipadState):
            return False
        return (self.r, self.c, self.l) == (other.r, other.c, other.l)

    def __repr__(self):
        return f"S(r={self.r}, c={self.c}, l={self.l})"


# ── Action ────────────────────────────────────────────────────────────────────

class SearchAction:
    """
    a = (r_a, c_a, l_a, sd)
    sd in {'scan', 'declare'}

    For sd='scan':    query window (r_a,c_a,l_a), pay step cost, get obs
    For sd='declare': assert helipad at (r_a,c_a,l_a), get terminal reward
    """
    def __init__(self, r_a: int, c_a: int, l_a: int, sd: str = 'scan'):
        self.r_a = r_a
        self.c_a = c_a
        self.l_a = l_a
        self.sd  = sd   # 'scan' or 'declare'

    def __hash__(self):
        return hash((self.r_a, self.c_a, self.l_a, self.sd))

    def __eq__(self, other):
        if not isinstance(other, SearchAction):
            return False
        return (self.r_a, self.c_a, self.l_a, self.sd) == \
               (other.r_a, other.c_a, other.l_a, other.sd)

    def __repr__(self):
        return f"A(r={self.r_a}, c={self.c_a}, l={self.l_a}, {self.sd})"


# ── Observation ───────────────────────────────────────────────────────────────

class HelipadObservation:
    """
    o = (detected, r_obs, c_obs, size_obs) — all integers.
    NULL_OBS (-1) when detected=False or action is declare.
    """
    def __init__(self,
                 detected: bool,
                 r_obs:    int = NULL_OBS,
                 c_obs:    int = NULL_OBS,
                 size_obs: int = NULL_OBS):
        self.detected = detected
        self.r_obs    = r_obs
        self.c_obs    = c_obs
        self.size_obs = size_obs

    def __hash__(self):
        return hash((self.detected, self.r_obs, self.c_obs, self.size_obs))

    def __eq__(self, other):
        if not isinstance(other, HelipadObservation):
            return False
        return (self.detected, self.r_obs, self.c_obs, self.size_obs) == \
               (other.detected, other.r_obs, other.c_obs, other.size_obs)

    def __repr__(self):
        if not self.detected:
            return "Obs(null)"
        return f"Obs(det r={self.r_obs} c={self.c_obs} sz={self.size_obs})"


NULL_OBSERVATION = HelipadObservation(False)


# ── Enumeration ───────────────────────────────────────────────────────────────

def enumerate_states(m: int = M) -> list:
    states = []
    for l in range(1, m + 1):
        for r in range(m - l + 1):
            for c in range(m - l + 1):
                states.append(HelipadState(r, c, l))
    return states


def enumerate_actions(m: int = M, lengths=None) -> list:
    """Returns all scan AND declare actions."""
    if lengths is None:
        lengths = ACTION_LENGTHS
    actions = []
    for sd in ('scan', 'declare'):
        for l_a in lengths:
            if l_a > m:
                raise ValueError(f"l_a={l_a} > M={m}")
            for r_a in range(m - l_a + 1):
                for c_a in range(m - l_a + 1):
                    actions.append(SearchAction(r_a, c_a, l_a, sd))
    return actions


def enumerate_scan_actions(m: int = M, lengths=None) -> list:
    """Returns only scan actions — used for real-world override."""
    if lengths is None:
        lengths = ACTION_LENGTHS
    actions = []
    for l_a in lengths:
        for r_a in range(m - l_a + 1):
            for c_a in range(m - l_a + 1):
                actions.append(SearchAction(r_a, c_a, l_a, 'scan'))
    return actions


ALL_STATES   = enumerate_states(M)
ALL_ACTIONS  = enumerate_actions(M, ACTION_LENGTHS)
SCAN_ACTIONS = enumerate_scan_actions(M, ACTION_LENGTHS)

assert len(ALL_STATES)   == EXPECTED_N_STATES,  \
    f"|S|={len(ALL_STATES)} expected {EXPECTED_N_STATES}"
assert len(ALL_ACTIONS)  == EXPECTED_N_ACTIONS, \
    f"|A|={len(ALL_ACTIONS)} expected {EXPECTED_N_ACTIONS}"
assert len(SCAN_ACTIONS) == EXPECTED_N_SCAN,    \
    f"|scan|={len(SCAN_ACTIONS)} expected {EXPECTED_N_SCAN}"

print(f"[domain] M={M}  TRUE_L={__import__('config').TRUE_L}  "
      f"|S|={len(ALL_STATES)}  |A|={len(ALL_ACTIONS)}  "
      f"|scan|={len(SCAN_ACTIONS)}")
