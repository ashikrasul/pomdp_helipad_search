"""
run.py — helipad_pomdp_v2
Entry point with visualisation and validation summary.
"""

import sys, os, argparse, random, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__)) #this priorizes local imports (config, domain, etc.) over global packages

# ── Config validation ─────────────────────────────────────────────────────────
def _validate_config():
    import config as cfg, math

    assert cfg.M >= 2
    assert 1 <= cfg.TRUE_L <= cfg.M
    for la in cfg.ACTION_LENGTHS:
        assert la <= cfg.M, f"l_a={la} > M={cfg.M}"

    noise_sum = sum(cfg.NOISE_DIST.values())
    assert abs(noise_sum - 1.0) < 1e-9, f"NOISE_DIST sums to {noise_sum}"

    for tname, table in [("D_RHO_TABLE", cfg.D_RHO_TABLE),
                          ("FP_RHO_TABLE", cfg.FP_RHO_TABLE)]:
        assert table[0][0] == 0.0, f"{tname} must start at rho=0"
        assert table[-1][1] == math.inf, f"{tname} must end at inf"

    assert cfg.EPSILON > 0
    assert 0 < cfg.GAMMA < 1
    assert cfg.K_PARTICLES > 0
    assert cfg.NUM_SIMS > 0

    print(f"[config] M={cfg.M}  TRUE_L={cfg.TRUE_L}"
          f"  ACTION_LENGTHS={cfg.ACTION_LENGTHS}")
    print(f"[config] NOISE_DIST={cfg.NOISE_DIST}")
    print(f"[config] NUM_SIMS={cfg.NUM_SIMS}  K={cfg.K_PARTICLES}"
          f"  gamma={cfg.GAMMA}  epsilon={cfg.EPSILON}")
    print(f"[config] DECLARE_THRESHOLD={cfg.DECLARE_THRESHOLD}"
          f"  MIN_SCANS={cfg.MIN_SCANS}")

_validate_config()

from config      import (NUM_SIMS, K_PARTICLES, DECLARE_THRESHOLD,
                          MIN_SCANS, MAX_STEPS, DECLARE_BONUS, WRONG_PENALTY,
                          GAMMA)
from domain      import HelipadState, ALL_STATES, ACTION_LENGTHS
from belief      import (rejection_sample, concentration, top_k,
                          compute_preferred_actions)
from environment import Environment
from pomcp       import TreeNode, plan, update_tree, q_table
from simulation  import StepLog, SimulationResult
from visualizer  import Visualizer
from config      import TRUE_L


def run_with_viz(
    true_r:  int   = 3,
    true_c:  int   = 6,
    true_l:  int   = None,
    seed:    int   = 42,
    prefix:  str   = "helipad_v2",
) -> SimulationResult:

    random.seed(seed); np.random.seed(seed)
    if true_l is None:
        true_l = TRUE_L

    env        = Environment(true_r, true_c, true_l)
    true_state = env.true_state
    vis        = Visualizer(true_state)

    root           = TreeNode()
    root.particles = [random.choice(ALL_STATES) for _ in range(K_PARTICLES)]

    result = SimulationResult(
        true_state=true_state, declared_state=None,
        success=False, total_steps=0, total_reward=0.0
    )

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
        print(f"\n── Step {step:02d}  conf={conf:.3f}  MAP={map_state}"
              f"  scans={scan_count}")

        # ── Plan ──────────────────────────────────────────────────────────────
        preferred_set = compute_preferred_actions(root.particles)
        t0     = time.time()
        action = plan(root, NUM_SIMS, preferred_set=preferred_set)
        t_plan = time.time() - t0

        top_q = q_table(root)[:5]
        print(f"  plan={t_plan:.1f}s  planner={action}")
        print("  Top-5 Q-values:")
        for a, q, n in top_q:
            mark = "  ◄" if a == action else ""
            print(f"    {a}  Q={q:+.3f}  N={n}{mark}")

        # ── Declaration guard ─────────────────────────────────────────────────
        if action.sd == 'declare':
            if scan_count >= MIN_SCANS and conf >= DECLARE_THRESHOLD:
                obs, r   = env.step(action)
                cumulative_r += discount_acc * r
                declared_state = HelipadState(action.r_a, action.c_a, action.l_a)
                result.declared_state = declared_state
                result.success        = (declared_state == true_state)
                result.total_reward   = cumulative_r
                result.total_steps    = step
                outcome = "CORRECT ✓" if result.success else "WRONG ✗"
                print(f"\n  >>> DECLARE {declared_state}  →  {outcome}"
                      f"  R={r:+.1f}")
                print(f"  >>> Cumulative: {cumulative_r:+.2f}")
                log = StepLog(
                    step=step, action=action, observation=obs,
                    reward=r, cumulative_r=cumulative_r,
                    map_state=declared_state, confidence=conf,
                    top5=top_k(root.particles, 5),
                    n_particles=len(root.particles),
                    plan_time_s=t_plan, declared=True
                )
                result.logs.append(log)
                vis.update(log)
                break
            else:
                reason = ("conf too low" if conf < DECLARE_THRESHOLD
                          else "too few scans")
                print(f"  [declare overridden — {reason}]")
                action = root.best_scan_action()
                print(f"  executing scan: {action}")

        # ── Execute scan ──────────────────────────────────────────────────────
        print(f"  executing: {action}")
        obs, reward = env.step(action)
        cumulative_r += discount_acc * reward
        discount_acc *= GAMMA
        scan_count   += 1
        print(f"  obs={obs}  R={reward:+.2f}  cumR={cumulative_r:+.2f}")

        # ── Belief update — rejection sampling ────────────────────────────────
        old_particles = list(root.particles)
        new_particles = rejection_sample(old_particles, action, obs, K_PARTICLES)

        # ── Tree update ───────────────────────────────────────────────────────
        root           = update_tree(root, action, obs)
        root.particles = new_particles

        new_map, new_conf = concentration(root.particles)
        new_t5            = top_k(root.particles, 5)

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
        vis.update(log)

    else:
        result.total_steps  = MAX_STEPS
        result.total_reward = cumulative_r
        print(f"\n  [END] max steps.  cumR={cumulative_r:+.2f}")

    vis.save(f"{prefix}_run.png")
    vis.save_trajectory(f"{prefix}_trajectory.png")
    vis.save_validation(f"{prefix}_validation.png")

    # ── Validation summary ────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  VALIDATION SUMMARY")
    print("=" * 65)
    print(f"  True state     : {result.true_state}")
    print(f"  Declared       : {result.declared_state}")
    print(f"  Success        : {result.success}")
    print(f"  Steps          : {result.total_steps}")
    print(f"  Total reward   : {result.total_reward:+.2f}")

    scan_logs = [l for l in result.logs if l.action.sd == 'scan']
    if scan_logs:
        scales = {}
        for log in scan_logs:
            scales[log.action.l_a] = scales.get(log.action.l_a, 0) + 1
        print("\n  Scale distribution (scans only):")
        for la in ACTION_LENGTHS:
            bar = "█" * scales.get(la, 0)
            print(f"    l={la:2d}: {scales.get(la,0):3d}  {bar}")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--r",      type=int,   default=3)
    parser.add_argument("--c",      type=int,   default=6)
    parser.add_argument("--l",      type=int,   default=None)
    parser.add_argument("--seed",   type=int,   default=42)
    parser.add_argument("--prefix", type=str,   default="helipad_v2")
    args = parser.parse_args()
    run_with_viz(true_r=args.r, true_c=args.c, true_l=args.l,
                 seed=args.seed, prefix=args.prefix)
