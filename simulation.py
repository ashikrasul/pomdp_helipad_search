"""
simulation.py — helipad_pomdp_v2
Outer execution loop.

Belief = root.particles (single source of truth, no external belief).
Updated each step via rejection sampling (paper Section 3.2).

Declaration logic:
  Inside tree:   declare(r_a,c_a,l_a) checked vs sampled s — provides signal
  Real world:    planner's best action checked:
                 - if declare AND conf >= DECLARE_THRESHOLD AND step >= MIN_SCANS:
                       execute, check vs true s*, episode ends
                 - if declare but conditions not met:
                       override with best scan action
                 - if scan: execute normally
"""

import time
import random
import numpy as np
from dataclasses import dataclass, field
from typing      import List, Optional, Tuple

from config      import (GAMMA, K_PARTICLES, NUM_SIMS,
                          DECLARE_THRESHOLD, MIN_SCANS, MAX_STEPS,
                          DECLARE_BONUS, WRONG_PENALTY)
from domain      import HelipadState, SearchAction, HelipadObservation, ALL_STATES
from models      import HelipadObservationModel
from belief      import (rejection_sample, concentration, top_k,
                          compute_preferred_actions)
from environment import Environment
from pomcp       import TreeNode, plan, update_tree, q_table


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class StepLog:
    step:             int
    action:           SearchAction
    observation:      HelipadObservation
    reward:           float
    cumulative_r:     float
    map_state:        HelipadState
    confidence:       float
    top5:             List[Tuple[HelipadState, float]]
    n_particles:      int
    plan_time_s:      float
    declared:         bool = False


@dataclass
class SimulationResult:
    true_state:     HelipadState
    declared_state: Optional[HelipadState]
    success:        bool
    total_steps:    int
    total_reward:   float
    logs:           List[StepLog] = field(default_factory=list)


# ── Main loop ─────────────────────────────────────────────────────────────────

def run(
    true_r:  int  = 3,
    true_c:  int  = 6,
    true_l:  int  = None,
    seed:    int  = 42,
    verbose: bool = True,
) -> SimulationResult:

    random.seed(seed)
    np.random.seed(seed)

    from config import TRUE_L
    if true_l is None:
        true_l = TRUE_L

    env        = Environment(true_r, true_c, true_l)
    true_state = env.true_state

    # ── Initialise belief = uniform particles in root ─────────────────────────
    root = TreeNode()
    root.particles = [random.choice(ALL_STATES) for _ in range(K_PARTICLES)]

    result = SimulationResult(
        true_state=true_state, declared_state=None,
        success=False, total_steps=0, total_reward=0.0
    )

    if verbose:
        print("=" * 65)
        print(f"  Helipad POMDP v2  |  true: {true_state}")
        print(f"  sims={NUM_SIMS}  K={K_PARTICLES}"
              f"  threshold={DECLARE_THRESHOLD:.0%}  seed={seed}")
        print("=" * 65)

    cumulative_r = 0.0
    discount_acc = 1.0
    scan_count   = 0

    for step in range(1, MAX_STEPS + 1):

        map_state, conf = concentration(root.particles)

        if verbose:
            print(f"\n── Step {step:02d}  conf={conf:.3f}  MAP={map_state}"
                  f"  scans={scan_count}")

        # ── Plan ──────────────────────────────────────────────────────────────
        preferred_set = compute_preferred_actions(root.particles)
        t0     = time.time()
        action = plan(root, NUM_SIMS, preferred_set=preferred_set)
        t_plan = time.time() - t0

        if verbose:
            print(f"  plan={t_plan:.1f}s  chosen={action}")
            top_q = q_table(root)[:5]
            print("  Top-5 Q-values:")
            for a, q, n in top_q:
                mark = "  ◄" if a == action else ""
                print(f"    {a}  Q={q:+.3f}  N={n}{mark}")

        # ── Declaration guard ─────────────────────────────────────────────────
        if action.sd == 'declare':
            if scan_count >= MIN_SCANS and conf >= DECLARE_THRESHOLD:
                # Execute declaration in real world
                obs, r   = env.step(action)
                cumulative_r += discount_acc * r
                declared_state = HelipadState(action.r_a, action.c_a, action.l_a)
                result.declared_state = declared_state
                result.success        = (declared_state == true_state)
                result.total_reward   = cumulative_r
                result.total_steps    = step
                outcome = "CORRECT ✓" if result.success else "WRONG ✗"
                if verbose:
                    print(f"\n  >>> DECLARE {declared_state}  →  {outcome}"
                          f"  R={r:+.1f}")
                    print(f"  >>> Cumulative: {cumulative_r:+.2f}")

                # Log declaration step
                log = StepLog(
                    step=step, action=action, observation=obs,
                    reward=r, cumulative_r=cumulative_r,
                    map_state=declared_state, confidence=conf,
                    top5=top_k(root.particles, 5),
                    n_particles=len(root.particles),
                    plan_time_s=t_plan, declared=True
                )
                result.logs.append(log)
                break

            else:
                # Override: conditions not met, use best scan action
                action = root.best_scan_action()
                if verbose:
                    reason = ("conf too low" if conf < DECLARE_THRESHOLD
                              else "too few scans")
                    print(f"  [declare overridden — {reason}]"
                          f"  using scan: {action}")

        # ── Execute scan ──────────────────────────────────────────────────────
        obs, reward = env.step(action)
        cumulative_r += discount_acc * reward
        discount_acc *= GAMMA
        scan_count   += 1

        if verbose:
            print(f"  obs={obs}  R={reward:+.2f}  cumR={cumulative_r:+.2f}")

        # ── Belief update — rejection sampling (paper Section 3.2) ───────────
        old_particles  = list(root.particles)
        new_particles  = rejection_sample(old_particles, action, obs, K_PARTICLES)

        # ── Tree update ───────────────────────────────────────────────────────
        root           = update_tree(root, action, obs)
        root.particles = new_particles   # inject updated belief into new root

        new_map, new_conf = concentration(root.particles)
        new_t5            = top_k(root.particles, 5)

        if verbose:
            print(f"  particles={len(root.particles)}"
                  f"  →  conf={new_conf:.3f}  MAP={new_map}")
            print("  Top-5:")
            for s, p in new_t5:
                mark = "  ◄ TRUE" if s == true_state else ""
                print(f"    {s}  {p:.4f}{mark}")

        log = StepLog(
            step=step, action=action, observation=obs,
            reward=reward, cumulative_r=cumulative_r,
            map_state=new_map, confidence=new_conf,
            top5=new_t5, n_particles=len(root.particles),
            plan_time_s=t_plan
        )
        result.logs.append(log)

    else:
        result.total_steps  = MAX_STEPS
        result.total_reward = cumulative_r
        if verbose:
            print(f"\n  [END] max steps reached."
                  f"  cumR={cumulative_r:+.2f}")

    return result


if __name__ == "__main__":
    result = run(verbose=True)
