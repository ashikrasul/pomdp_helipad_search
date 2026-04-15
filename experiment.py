"""
experiment.py — helipad_pomdp_v2
==================================
Batch experiment runner. Runs multiple seeds and reports statistics.

Usage examples
--------------
# Default: 10 seeds, preferred actions ON, true helipad at (3,6,2)
python experiment.py

# Custom: 20 seeds, different true state
python experiment.py --seeds 20 --r 5 --c 4 --l 2

# Compare preferred vs agnostic (runs both modes)
python experiment.py --compare --seeds 10

# Single seed with verbose output + plots
python experiment.py --seeds 1 --seed_start 42 --verbose

# Agnostic mode only
python experiment.py --no_preferred --seeds 10
"""

import sys, os, argparse, random, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))


def run_batch(
    n_seeds:       int   = 10,
    seed_start:    int   = 0,
    true_r:        int   = 3,
    true_c:        int   = 6,
    true_l:        int   = None,
    use_preferred: bool  = True,
    verbose:       bool  = False,
    save_plots:    bool  = False,
    prefix:        str   = "exp",
) -> dict:
    """
    Run n_seeds episodes and collect statistics.
    Returns summary dict.
    """
    import config
    config.USE_PREFERRED_ACTIONS = use_preferred
    if true_l is None:
        true_l = config.TRUE_L

    # Force reimport of modules that cache config values
    import importlib
    for mod_name in ['domain', 'models', 'belief', 'pomcp', 'simulation']:
        if mod_name in sys.modules:
            importlib.reload(sys.modules[mod_name])

    from simulation import run

    results      = []
    total_time   = 0.0
    mode_label   = "preferred" if use_preferred else "agnostic"

    print(f"\n{'='*60}")
    print(f"  Mode: {mode_label.upper()}")
    print(f"  True state: S(r={true_r}, c={true_c}, l={true_l})")
    print(f"  Seeds: {seed_start} to {seed_start + n_seeds - 1}")
    print(f"{'='*60}")

    for i in range(n_seeds):
        seed = seed_start + i
        t0   = time.time()
        r    = run(true_r=true_r, true_c=true_c, true_l=true_l,
                   seed=seed, verbose=verbose)
        elapsed = time.time() - t0
        total_time += elapsed

        results.append(r)
        mark    = "✓" if r.success else "✗"
        declare = str(r.declared_state) if r.declared_state else "—"
        print(f"  seed={seed:3d}: {mark}  steps={r.total_steps:3d}"
              f"  R={r.total_reward:+7.1f}  declared={declare}"
              f"  ({elapsed:.1f}s)")

    # ── Statistics ────────────────────────────────────────────────────────────
    n_success   = sum(1 for r in results if r.success)
    n_declared  = sum(1 for r in results if r.declared_state is not None)
    rewards     = [r.total_reward for r in results]
    steps       = [r.total_steps  for r in results]
    steps_decl  = [r.total_steps  for r in results if r.declared_state]

    summary = {
        "mode":            mode_label,
        "n_seeds":         n_seeds,
        "success_rate":    n_success / n_seeds,
        "declare_rate":    n_declared / n_seeds,
        "mean_reward":     float(np.mean(rewards)),
        "std_reward":      float(np.std(rewards)),
        "mean_steps":      float(np.mean(steps)),
        "mean_steps_decl": float(np.mean(steps_decl)) if steps_decl else None,
        "total_time_s":    total_time,
    }

    print(f"\n  --- {mode_label.upper()} SUMMARY ({n_seeds} seeds) ---")
    print(f"  Success rate    : {n_success}/{n_seeds} = {summary['success_rate']:.0%}")
    print(f"  Declaration rate: {n_declared}/{n_seeds} = {summary['declare_rate']:.0%}")
    print(f"  Mean reward     : {summary['mean_reward']:+.2f}  ±{summary['std_reward']:.2f}")
    print(f"  Mean steps      : {summary['mean_steps']:.1f}")
    if steps_decl:
        print(f"  Mean steps (declared): {summary['mean_steps_decl']:.1f}")
    print(f"  Total time      : {total_time:.1f}s  ({total_time/n_seeds:.1f}s/seed)")

    if save_plots:
        _save_summary_plot(results, summary, prefix)

    return summary


def compare_modes(
    n_seeds:    int = 10,
    seed_start: int = 0,
    true_r:     int = 3,
    true_c:     int = 6,
    true_l:     int = None,
):
    """
    Run both preferred and agnostic modes on the same seeds.
    Prints a side-by-side comparison.
    """
    s_pref = run_batch(n_seeds, seed_start, true_r, true_c, true_l,
                       use_preferred=True,  prefix="preferred")
    s_agno = run_batch(n_seeds, seed_start, true_r, true_c, true_l,
                       use_preferred=False, prefix="agnostic")

    print(f"\n{'='*60}")
    print(f"  COMPARISON SUMMARY  ({n_seeds} seeds each)")
    print(f"{'='*60}")
    print(f"  {'Metric':<25} {'Preferred':>12} {'Agnostic':>12}")
    print(f"  {'-'*49}")
    metrics = [
        ("Success rate",     "success_rate",    ".0%"),
        ("Declaration rate", "declare_rate",    ".0%"),
        ("Mean reward",      "mean_reward",     "+.2f"),
        ("Std reward",       "std_reward",      ".2f"),
        ("Mean steps",       "mean_steps",      ".1f"),
    ]
    for label, key, fmt in metrics:
        pv = s_pref[key]
        av = s_agno[key]
        pf = f"{pv:{fmt}}" if pv is not None else "—"
        af = f"{av:{fmt}}" if av is not None else "—"
        print(f"  {label:<25} {pf:>12} {af:>12}")


def _save_summary_plot(results, summary, prefix):
    """Save a summary plot across all seeds."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle(
            f"Experiment Summary — {summary['mode'].upper()}"
            f"  ({summary['n_seeds']} seeds)", fontsize=12
        )

        # 1. Reward distribution
        rewards = [r.total_reward for r in results]
        axes[0].hist(rewards, bins=10, color="#3498db", edgecolor="white")
        axes[0].axvline(np.mean(rewards), color="red", ls="--",
                        label=f"mean={np.mean(rewards):+.1f}")
        axes[0].set_xlabel("Total reward"); axes[0].set_ylabel("Count")
        axes[0].set_title("Reward Distribution"); axes[0].legend()

        # 2. Steps to declare
        steps = [r.total_steps for r in results if r.declared_state]
        if steps:
            axes[1].hist(steps, bins=range(1, max(steps)+2),
                         color="#2ecc71", edgecolor="white")
            axes[1].axvline(np.mean(steps), color="red", ls="--",
                            label=f"mean={np.mean(steps):.1f}")
            axes[1].set_xlabel("Steps to declare"); axes[1].set_ylabel("Count")
            axes[1].set_title("Steps to Declaration"); axes[1].legend()
        else:
            axes[1].text(0.5, 0.5, "No declarations", ha="center", va="center")

        # 3. Success / failure pie
        n_ok   = sum(1 for r in results if r.success)
        n_fail = sum(1 for r in results if r.declared_state and not r.success)
        n_none = sum(1 for r in results if not r.declared_state)
        axes[2].pie(
            [n_ok, n_fail, n_none],
            labels=[f"Correct ({n_ok})", f"Wrong ({n_fail})",
                    f"No declare ({n_none})"],
            colors=["#2ecc71", "#e74c3c", "#95a5a6"],
            autopct="%1.0f%%", startangle=90
        )
        axes[2].set_title("Outcome Distribution")

        path = f"{prefix}_summary.png"
        fig.tight_layout()
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  [plot saved → {path}]")
    except Exception as e:
        print(f"  [plot failed: {e}]")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Batch experiment runner for helipad POMDP"
    )
    parser.add_argument("--seeds",       type=int,  default=10,
                        help="Number of seeds to run (default: 10)")
    parser.add_argument("--seed_start",  type=int,  default=0,
                        help="Starting seed (default: 0)")
    parser.add_argument("--r",           type=int,  default=3,
                        help="True helipad row (default: 3)")
    parser.add_argument("--c",           type=int,  default=6,
                        help="True helipad col (default: 6)")
    parser.add_argument("--l",           type=int,  default=None,
                        help="True helipad size (default: config.TRUE_L=2)")
    parser.add_argument("--compare",     action="store_true",
                        help="Compare preferred vs agnostic modes")
    parser.add_argument("--no_preferred",action="store_true",
                        help="Use agnostic mode (no preferred actions)")
    parser.add_argument("--verbose",     action="store_true",
                        help="Print step-by-step output for each seed")
    parser.add_argument("--plots",       action="store_true",
                        help="Save summary plots")
    parser.add_argument("--prefix",      type=str,  default="exp",
                        help="Output file prefix (default: exp)")
    args = parser.parse_args()

    if args.compare:
        compare_modes(
            n_seeds=args.seeds, seed_start=args.seed_start,
            true_r=args.r, true_c=args.c, true_l=args.l
        )
    else:
        use_preferred = not args.no_preferred
        run_batch(
            n_seeds=args.seeds, seed_start=args.seed_start,
            true_r=args.r, true_c=args.c, true_l=args.l,
            use_preferred=use_preferred,
            verbose=args.verbose,
            save_plots=args.plots,
            prefix=args.prefix,
        )
