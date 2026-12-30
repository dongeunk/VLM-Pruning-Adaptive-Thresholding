"""Recreate the Fixed C figure for README section 7.2 from the published CSV."""
import argparse
from pathlib import Path

from plot_followup import plt, read, style


def plot(destination):
    style()
    rows = sorted(read("alpha-sweep/fixed-expanded.csv"), key=lambda row: float(row["c"]))
    x = [float(row["c"]) for row in rows]
    if len(x) != 25 or len(set(x)) != len(x):
        raise ValueError("Expected 25 distinct Fixed C measurements")
    fig, ax = plt.subplots(figsize=(12.4, 6.1))
    fig.subplots_adjust(left=.073, right=.97, top=.80, bottom=.16)
    fig.text(.04, .905, "고정 복잡도 계수 C에 따른 성능 변화", fontsize=20, weight="bold")
    fig.text(.04, .838, "Full 대비 평균 상대 성능 (%)", color="#415874", fontsize=12)
    ax.set_xlim(-.027, 1.277)
    ax.set_ylim(90.7, 98.85)
    ax.set_yticks(range(91, 99))
    ticks = [i / 10 for i in range(13)] + [1.25]
    ax.set_xticks(ticks, [f"{t:.2f}" for t in ticks], fontsize=10)
    ax.set_xlabel("고정 복잡도 계수 C", fontsize=13, labelpad=11)
    ax.grid(axis="y", color="#dce5ed", lw=.9)
    ax.tick_params(length=0, pad=8)
    ax.set_axisbelow(True)
    ax.axvline(1, color="#8598ab", lw=1.15, linestyle=(0, (4, 4)), zorder=1)
    ax.text(1, 98.05, "기본값 1.00", fontsize=11, color="#506783", ha="center",
            va="center", bbox=dict(fc="white", ec="none", pad=3))
    for k, color, marker in [(64, "#175cb2", "o"), (128, "#bb4d15", "D")]:
        y = [float(row[f"score{k}"]) for row in rows]
        ax.plot(x, y, color=color, label=f"K{k}", lw=2.35, marker=marker, ms=6.4,
                markeredgecolor="white", markeredgewidth=.95, zorder=3)
        i = y.index(max(y))
        ax.scatter(x[i], y[i], s=140, marker=marker, edgecolors=color, facecolors="white",
                   linewidths=2, zorder=4)
        ax.scatter(x[i], y[i], s=32, marker=marker, color=color, zorder=5)
        label_y = y[i] + .86 if k == 128 else y[i] - 1.52
        ax.annotate(f"K{k} 최고   C={x[i]:.2f}  ·  {y[i]:.3f}%", xy=(x[i], y[i]),
                    xytext=(x[i], label_y), ha="center", va="center", color=color,
                    fontsize=12.5, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=.42", fc="#fff3e9" if k == 128 else "#eaf3ff", ec="none"),
                    arrowprops=dict(arrowstyle="-", lw=1.3, color=color, shrinkB=7, shrinkA=0))
    fig.legend(loc="upper right", bbox_to_anchor=(.975, .974), ncol=2,
               frameon=False, handlelength=2.1, columnspacing=1.6, fontsize=13)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, facecolor="white", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output PNG file")
    plot(parser.parse_args().output)
