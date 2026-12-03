"""Loss-vs-time figure from the summary table.

Usage: python -m benchmarks.figures [--quick]

Reads results/tables/loss_time.csv and writes results/figures/loss_vs_time.pdf
and .png: one panel per scenario, mean loss gap to the target (25 Lloyd
iterations) against mean fit time, with +-2 MCSE bars.
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402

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
    "base": "base: $n=10^5$, $d=16$, $k=20$, overlapping",
    "separated": "separated: as base, separation 6",
    "small-low-d": "small, low-d: $n=10^4$, $d=2$, $k=10$",
}


def plot_loss_vs_time(table):
    scenarios = [s for s in config.SCENARIOS if s in set(table.scenario)]
    fig, axes = plt.subplots(1, len(scenarios), figsize=(10, 3.4),
                             squeeze=False)
    for ax, scenario in zip(axes[0], scenarios):
        sub = table[table.scenario == scenario]
        for method, style in STYLE.items():
            rows = sub[sub.method == method].sort_values("budget")
            if rows.empty:
                continue
            ax.errorbar(1e3 * rows.time_mean, 100 * rows.gap_mean,
                        yerr=200 * rows.gap_mcse, xerr=2e3 * rows.time_mcse,
                        markersize=4, linewidth=1.2, capsize=0, **style)
        ax.axhline(0, color="gray", linewidth=0.8, zorder=0)
        ax.set_xscale("log")
        # Linear within +-1%, logarithmic beyond: early iterates are far off.
        ax.set_yscale("symlog", linthresh=1, linscale=1.5)
        ax.set_yticks(Y_TICKS)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(TITLES.get(scenario, scenario), fontsize=9)
        ax.set_xlabel("fit time (ms, one thread)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0, 0].set_ylabel("loss above 25-iteration Lloyd (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(STYLE),
               frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    stem = "_quick" if args.quick else ""

    table = pd.read_csv(TABLE_DIR / f"loss_time{stem}.csv")
    fig = plot_loss_vs_time(table)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"loss_vs_time{stem}.{ext}", bbox_inches="tight",
                    dpi=200)
    print(f"saved {FIG_DIR}/loss_vs_time{stem}.pdf and .png")


if __name__ == "__main__":
    main()
