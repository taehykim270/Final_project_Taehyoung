"""Benchmark figures from the summary tables.

Usage: python -m benchmarks.figures [--quick]

Reads results/tables/loss_time.csv and time_to_target.csv and writes, as .pdf
and .png in results/figures/:

- loss_vs_time: one panel per scenario, mean loss gap to the target (25 Lloyd
  iterations) against mean fit time, with +-2 MCSE bars.
- time_to_target: one panel per scenario, mean time for KMeans and EMeans to
  reach the target (exact target, no tolerance), with the speed-up.
  MiniBatchKMeans gets its gap after its largest budget if it never reaches it.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

from . import config

TABLE_DIR = Path("results/tables")
FIG_DIR = Path("results/figures")
# Colorblind-safe (Okabe-Ito); markers keep methods apart in grayscale.
STYLE = {
    "KMeans": dict(color="#000000", marker="o", label="KMeans (Lloyd)"),
    "MiniBatchKMeans": dict(color="#E69F00", marker="s",
                            label="MiniBatchKMeans"),
    "EMeans": dict(color="#0072B2", marker="^", label="EMeans"),
    "EMeans-no-revival": dict(color="#56B4E9", marker="v", linestyle="--",
                              label="EMeans, revival off"),
}
Y_TICKS = [-1, -0.5, 0, 0.5, 1, 2, 5, 10, 20]
TITLES = {
    "base": "base ($n=10^5$, $d=16$, $k=20$)",
    "separated": "separated (as base, wider gaps)",
    "small-low-d": "small, low-d ($n=10^4$, $d=2$, $k=10$)",
}
TTT_TITLES = {
    "base": "mid-size, overlapping\n($n=10^5$, $d=16$, $k=20$)",
    "separated": "mid-size, well separated\n($n=10^5$, $d=16$, $k=20$)",
    "small-low-d": "small, 2-D\n($n=10^4$, $d=2$, $k=10$)",
}


def plot_loss_vs_time(table):
    scenarios = [s for s in config.SCENARIOS if s in set(table.scenario)]
    fig, axes = plt.subplots(1, len(scenarios), figsize=(8, 3.2),
                             squeeze=False)
    for ax, scenario in zip(axes[0], scenarios):
        sub = table[table.scenario == scenario]
        for method, style in STYLE.items():
            rows = sub[sub.method == method].sort_values("budget")
            if rows.empty:
                continue
            ax.errorbar(1e3 * rows.time_mean, 100 * rows.gap_mean,
                        yerr=200 * rows.gap_mcse, xerr=2e3 * rows.time_mcse,
                        markersize=5, linewidth=1.5, capsize=0, **style)
        ax.axhline(0, color="gray", linewidth=0.8, zorder=0)
        ax.set_xscale("log")
        # Linear within +-1%, logarithmic beyond: early iterates are far off.
        ax.set_yscale("symlog", linthresh=1, linscale=1.5)
        ax.set_yticks(Y_TICKS)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(TITLES.get(scenario, scenario), fontsize=10)
        ax.set_xlabel("fit time (ms)", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    axes[0, 0].set_ylabel("loss above Lloyd, 25 iter. (%)", fontsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(STYLE),
               frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=0.8)
    return fig


def _ms(seconds):
    ms = 1e3 * seconds
    return f"{ms:.0f} ms" if ms >= 10 else f"{ms:.1f} ms"


def plot_time_to_target(ttt, table):
    ttt = ttt[ttt.tolerance == 0]
    scenarios = [s for s in config.SCENARIOS if s in set(ttt.scenario)]
    fig, axes = plt.subplots(1, len(scenarios), figsize=(7, 2.8),
                             squeeze=False)
    for ax, scenario in zip(axes[0], scenarios):
        sub = ttt[ttt.scenario == scenario].set_index("method")
        km, em = sub.loc["KMeans"], sub.loc["EMeans"]
        xmax = 1.9 * max(km.time_mean, em.time_mean if em.reached else 0)
        pad = 0.02 * xmax

        ax.barh(2, km.time_mean, height=0.6, color=STYLE["KMeans"]["color"])
        ax.text(km.time_mean + pad, 2, _ms(km.time_mean), va="center",
                fontsize=9)
        km_label = f"KMeans\n{int(km.budget)} iterations"

        if em.reached:
            ax.barh(1, em.time_mean, height=0.6,
                    color=STYLE["EMeans"]["color"])
            speedup = em.speedup_vs_kmeans
            verdict = (f"{speedup:.1f}$\\times$ faster" if speedup >= 1
                       else f"{1 / speedup:.2f}$\\times$ slower")
            ax.text(em.time_mean + pad, 1, f"{_ms(em.time_mean)}\n{verdict}",
                    va="center", fontsize=9, fontweight="bold")
            em_label = f"EMeans\n{int(em.budget)} epochs"
        else:
            ax.text(pad, 1, "never reaches it", va="center", fontsize=8.5,
                    color="#555555")
            em_label = "EMeans"

        mb = sub.loc["MiniBatchKMeans"]
        if mb.reached:
            ax.barh(0, mb.time_mean, height=0.6,
                    color=STYLE["MiniBatchKMeans"]["color"])
            ax.text(mb.time_mean + pad, 0, _ms(mb.time_mean), va="center",
                    fontsize=9)
            xmax = max(xmax, 1.3 * mb.time_mean)
        else:
            rows = table[(table.scenario == scenario)
                         & (table.method == "MiniBatchKMeans")]
            last = rows.sort_values("budget").iloc[-1]
            ax.text(pad, 0, f"never reaches it\n(+{100 * last.gap_mean:.1f}% "
                    f"at {int(last.budget)} epochs)", va="center",
                    fontsize=8.5, color="#555555")

        ax.set_yticks([2, 1, 0], [km_label, em_label, "MiniBatch-\nKMeans"],
                      fontsize=9)
        ax.set_ylim(-0.6, 2.6)
        ax.set_xlim(0, xmax)
        ax.xaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda x, _: f"{1e3 * x:g}"))
        ax.set_title(TTT_TITLES.get(scenario, scenario), fontsize=9.5)
        ax.set_xlabel("time (ms)", fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout(w_pad=0.8)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    stem = "_quick" if args.quick else ""

    table = pd.read_csv(TABLE_DIR / f"loss_time{stem}.csv")
    ttt = pd.read_csv(TABLE_DIR / f"time_to_target{stem}.csv")
    figures = {"loss_vs_time": plot_loss_vs_time(table),
               "time_to_target": plot_time_to_target(ttt, table)}
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        for ext in ("pdf", "png"):
            fig.savefig(FIG_DIR / f"{name}{stem}.{ext}", bbox_inches="tight",
                        dpi=200)
        print(f"saved {FIG_DIR}/{name}{stem}.pdf and .png")


if __name__ == "__main__":
    main()
