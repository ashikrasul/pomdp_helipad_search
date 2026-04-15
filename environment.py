"""
environment.py — helipad_pomdp_v2
True world. Holds true state s*. Generates real observations and rewards.

step(action):
  scan:    returns (obs, -1)       obs sampled from P(o|s*,a)
  declare: returns (NULL, +500/-200) checked against true s*
           — the ONLY place true s* is accessed
"""

from domain  import HelipadState, SearchAction, HelipadObservation, NULL_OBSERVATION
from models  import generative_step
from config  import TRUE_L, M


class Environment:
    def __init__(self, true_r: int, true_c: int, true_l: int = TRUE_L):
        if true_r + true_l > M or true_c + true_l > M:
            raise ValueError(
                f"Helipad S(r={true_r},c={true_c},l={true_l}) "
                f"outside {M}x{M} grid."
            )
        self._true_state = HelipadState(true_r, true_c, true_l)

    @property
    def true_state(self) -> HelipadState:
        return self._true_state

    def step(self, action: SearchAction):
        """
        Execute action against true state s*.
        Returns (obs, reward).
        For declare: obs=NULL, reward=+500 if correct else -200.
        """
        _, obs, r, _ = generative_step(self._true_state, action)
        return obs, r
