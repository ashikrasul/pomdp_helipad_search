"""
visualizer.py — helipad_pomdp_v2
Four-panel figure + trajectory + validation plots.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from typing import List

from config  import M, DECLARE_THRESHOLD, ACTION_LENGTHS
from domain  import HelipadState
from belief  import marginal_grid
from simulation import StepLog


class Visualizer:

    def __init__(self, true_state: HelipadState):
        self.true_state = true_state
        self.fig = plt.figure(figsize=(14, 10))
        self.fig.suptitle("Helipad POMDP v2", fontsize=13, y=0.98)
        gs = self.fig.add_gridspec(
            2, 2, hspace=0.38, wspace=0.32,
            left=0.08, right=0.96, top=0.92, bottom=0.07
        )
        self.ax_belief = self.fig.add_subplot(gs[0, 0])
        self.ax_conf   = self.fig.add_subplot(gs[0, 1])
        self.ax_scales = self.fig.add_subplot(gs[1, 0])
        self.ax_top5   = self.fig.add_subplot(gs[1, 1])

        self.step_nums   : List[int]   = []
        self.confs       : List[float] = []
        self.scale_counts = {la: 0 for la in ACTION_LENGTHS}
        self.all_logs    : List[StepLog] = []

    def update(self, log: StepLog) -> None:
        self.all_logs.append(log)
        self.step_nums.append(log.step)
        self.confs.append(log.confidence)
        if log.action.sd == 'scan':
            self.scale_counts[log.action.l_a] = \
                self.scale_counts.get(log.action.l_a, 0) + 1
        self._draw_belief(log)
        self._draw_confidence()
        self._draw_scales()
        self._draw_top5(log)

    def save(self, path="helipad_v2_run.png"):
        self.fig.savefig(path, dpi=120, bbox_inches="tight")
        print(f"[Visualizer] Saved → {path}")

    def save_trajectory(self, path="helipad_v2_trajectory.png"):
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.set_xlim(-0.5, M-0.5); ax.set_ylim(-0.5, M-0.5)
        ax.set_aspect("equal"); ax.invert_yaxis()
        ax.set_title("Query Trajectory  (blue=early → red=late)", fontsize=11)
        ax.set_xlabel("col (c)"); ax.set_ylabel("row (r)")
        for i in range(M + 1):
            ax.axhline(i-0.5, color="lightgray", lw=0.4)
            ax.axvline(i-0.5, color="lightgray", lw=0.4)

        scan_logs = [l for l in self.all_logs if l.action.sd == 'scan']
        n = max(len(scan_logs), 1)
        cmap = plt.cm.coolwarm
        for i, log in enumerate(scan_logs):
            a     = log.action
            color = cmap(i / (n-1) if n > 1 else 0.5)
            rect  = patches.Rectangle(
                (a.c_a-0.5, a.r_a-0.5), a.l_a, a.l_a,
                linewidth=1.2, edgecolor=color,
                facecolor=(*color[:3], 0.06)
            )
            ax.add_patch(rect)
            ax.text(a.c_a + a.l_a/2 - 0.5, a.r_a + a.l_a/2 - 0.5,
                    str(log.step), fontsize=5, ha="center", va="center",
                    color=color)

        # Mark declared cell if any
        decl_logs = [l for l in self.all_logs if l.declared]
        for log in decl_logs:
            a = log.action
            rect = patches.Rectangle(
                (a.c_a-0.5, a.r_a-0.5), a.l_a, a.l_a,
                linewidth=2.5, edgecolor="gold",
                facecolor=(1,1,0,0.15), linestyle="--"
            )
            ax.add_patch(rect)

        ts = self.true_state
        ax.plot(ts.c, ts.r, "*", color="lime", markersize=14,
                markeredgecolor="black", markeredgewidth=0.8, zorder=5,
                label=f"True: {ts}")
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"[Visualizer] Trajectory → {path}")

    def save_validation(self, path="helipad_v2_validation.png"):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        fig.suptitle("Validation Plots", fontsize=12)

        ax = axes[0]
        ax.plot(self.step_nums, self.confs, "b-o", markersize=5, lw=1.8)
        ax.axhline(DECLARE_THRESHOLD, color="red", ls="--", lw=1.2,
                   label=f"threshold={DECLARE_THRESHOLD:.0%}")
        ax.set_xlabel("step"); ax.set_ylabel("MAP confidence")
        ax.set_title("Confidence over time"); ax.legend(fontsize=8)
        ax.set_ylim(0, 1.05); ax.grid(True, alpha=0.3)

        ax2 = axes[1]
        colors = ["#4878CF","#6ACC65","#D65F5F","#B47CC7","#C4AD66"]
        labels = [str(la) for la in ACTION_LENGTHS]
        counts = [self.scale_counts.get(la, 0) for la in ACTION_LENGTHS]
        bars   = ax2.bar(labels, counts, color=colors, edgecolor="white")
        for bar, cnt in zip(bars, counts):
            if cnt > 0:
                ax2.text(bar.get_x() + bar.get_width()/2,
                         bar.get_height() + 0.1, str(cnt),
                         ha="center", va="bottom", fontsize=9)
        ax2.set_xlabel("action window size l_a")
        ax2.set_ylabel("times selected")
        ax2.set_title("Action Scale Distribution (scan only)")
        ax2.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"[Visualizer] Validation → {path}")

    # ── Private panels ────────────────────────────────────────────────────────

    def _draw_belief(self, log: StepLog) -> None:
        ax = self.ax_belief; ax.cla()
        ax.set_facecolor("#1a1a2e")
        ax.set_xlim(-0.5, M-0.5); ax.set_ylim(M-0.5, -0.5)
        ax.set_aspect("equal")
        for i in range(M+1):
            ax.axhline(i-0.5, color="white", lw=0.3, alpha=0.3)
            ax.axvline(i-0.5, color="white", lw=0.3, alpha=0.3)

        # Draw top-5 states as coloured rectangles
        max_p = log.top5[0][1] if log.top5 else 1.0
        for s, p in log.top5:
            alpha = 0.3 + 0.6 * (p / max_p)
            color = "lime" if s == self.true_state else "orange"
            rect  = patches.Rectangle(
                (s.c-0.5, s.r-0.5), s.l, s.l,
                facecolor=color, alpha=alpha, zorder=2
            )
            ax.add_patch(rect)
            ax.text(s.c + s.l/2 - 0.5, s.r + s.l/2 - 0.5,
                    f"{p:.2f}", fontsize=6, ha="center", va="center",
                    color="black", zorder=3)

        # Query window (scan only)
        if log.action.sd == 'scan':
            a = log.action
            rect = patches.Rectangle(
                (a.c_a-0.5, a.r_a-0.5), a.l_a, a.l_a,
                lw=2, edgecolor="cyan", facecolor="none", zorder=4
            )
            ax.add_patch(rect)

        # True state star
        ts = self.true_state
        ax.plot(ts.c, ts.r, "*", color="lime", markersize=12,
                markeredgecolor="black", markeredgewidth=0.7, zorder=5)

        title = (f"DECLARED: {log.map_state}" if log.declared
                 else f"Belief  Step {log.step}  {log.action.sd.upper()}"
                      f"  l_a={log.action.l_a}")
        col = ("green" if (log.declared and log.map_state == self.true_state)
               else "red" if log.declared else "white")
        ax.set_title(f"{title}\nconf={log.confidence:.3f}", fontsize=8, color=col)
        ax.set_xlabel("col (c)", fontsize=8); ax.set_ylabel("row (r)", fontsize=8)
        ax.tick_params(labelsize=7)

    def _draw_confidence(self) -> None:
        ax = self.ax_conf; ax.cla()
        ax.plot(self.step_nums, self.confs, "b-o", markersize=4, lw=1.5)
        ax.axhline(DECLARE_THRESHOLD, color="red", ls="--", lw=1.2,
                   label=f"threshold={DECLARE_THRESHOLD:.0%}")
        ax.set_xlim(left=1); ax.set_ylim(0, 1.02)
        ax.set_xlabel("step", fontsize=8); ax.set_ylabel("MAP confidence", fontsize=8)
        ax.set_title("Confidence of MAP State", fontsize=9)
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3); ax.tick_params(labelsize=7)

    def _draw_scales(self) -> None:
        ax = self.ax_scales; ax.cla()
        colors = ["#4878CF","#6ACC65","#D65F5F","#B47CC7"]
        labels = [str(la) for la in ACTION_LENGTHS]
        counts = [self.scale_counts.get(la, 0) for la in ACTION_LENGTHS]
        bars   = ax.bar(labels, counts, color=colors, edgecolor="white")
        for bar, cnt in zip(bars, counts):
            if cnt > 0:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.05, str(cnt),
                        ha="center", va="bottom", fontsize=8)
        ax.set_xlabel("l_a", fontsize=8); ax.set_ylabel("count", fontsize=8)
        ax.set_title("Action Scale Distribution", fontsize=9)
        ax.grid(True, axis="y", alpha=0.3); ax.tick_params(labelsize=7)

    def _draw_top5(self, log: StepLog) -> None:
        ax = self.ax_top5; ax.cla()
        if not log.top5:
            return
        states = [str(s) for s, _ in log.top5]
        probs  = [p for _, p in log.top5]
        colors = ["#2ecc71" if s == self.true_state else "#3498db"
                  for s, _ in log.top5]
        y = np.arange(len(states))
        ax.barh(y, probs, color=colors, edgecolor="white")
        ax.set_yticks(y); ax.set_yticklabels(states, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("particle fraction", fontsize=8)
        ax.set_title("Top-5 Posterior  (green=true)", fontsize=9)
        ax.grid(True, axis="x", alpha=0.3); ax.tick_params(labelsize=7)
        for i, p in enumerate(probs):
            ax.text(p + 0.001, i, f"{p:.3f}", va="center", fontsize=7)
