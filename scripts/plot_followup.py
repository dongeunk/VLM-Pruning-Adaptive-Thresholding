"""Render the two follow-up plots from published aggregates. No inference."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / "results" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def style():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for family in ("Noto Sans CJK KR", "Noto Sans CJK JP", "Malgun Gothic", "AppleGothic", "NanumGothic"):
        if family in fonts:
            break
    else:
        raise RuntimeError("Install Noto Sans CJK, Malgun Gothic, AppleGothic or NanumGothic")
    plt.rcParams.update({"font.family": family, "font.size": 12, "text.color": "#182c44",
                         "axes.titlecolor": "#182c44", "axes.labelcolor": "#395268",
                         "xtick.color": "#395268", "ytick.color": "#395268",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#c9d4df"})


def sweep(dest):
    data = read("alpha-sweep/performance.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.subplots_adjust(left=.055, right=.97, top=.73, bottom=.19, wspace=.16)
    fig.text(.032, .91, "토큰 예산별 α와 평균 상대 성능 (%)", size=19, weight="bold")
    colors = ["#172b4a", "#356acd", "#a14192", "#d95d12", "#008476"]
    for ax, k in zip(axes, ("64", "128")):
        rows = [r for r in data if r["k"] == k]
        x = [float(r["alpha"]) for r in rows]
        ax.set_title("K" + k, loc="left", weight="bold")
        ax.grid(axis="y", color="#dfe7ef")
        ax.tick_params(length=0, pad=6)
        for method, color, marker in zip(list(rows[0])[2:], colors, "os^DP"):
            y = [float(r[method]) for r in rows]
            ax.plot(x, y, marker=marker, ms=4, color=color, lw=1.65, label=method)
            i = np.argmax(y)
            ax.scatter(x[i], y[i], s=90, color=color, edgecolor="white", zorder=5)
        ax.set_xticks(x[0:13:5] + x[14::5], ["0", ".0025", ".0050", ".0075", ".0100", ".0125"])
        ax.set_xlabel("α", labelpad=3)
        ax.set_ylim((90.85, 95.2) if k == "64" else (94.80, 97.88))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .895),
               ncol=5, frameon=False, columnspacing=1.7)
    fig.text(.033, .032, "큰 점은 방법별 최고 관측값이다. 두 패널의 세로축 범위가 다르다.", color="#48637c")
    fig.savefig(dest / "matched-alpha.png", dpi=150)
    plt.close(fig)


def heatmap(dest):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.15))
    fig.subplots_adjust(left=.087, right=.97, top=.75, bottom=.23, wspace=.23)
    fig.text(.035, .9, "Laplacian 상위 10% 제외 후 계수 범위별 평균 상대 성능 (%)", size=18, weight="bold")
    fig.text(.035, .816, "가로축은 상한, 세로축은 하한이다. 각 패널에서 색이 진할수록 점수가 높다.", color="#48637c")
    for ax, k, color in zip(axes, [64, 128], ["#165585", "#01675f"]):
        rows = read(f"normalization/ranking-k{k}.csv")
        scores = {(float(r["lower_bound"]), float(r["upper_bound"])): float(r["mean_relative"])
                  for r in rows if float(r["trim_percent"]) == 10 and r["upper_bound"] and float(r["upper_bound"]) <= 1.25}
        lows = sorted({l for l, _ in scores})
        highs = sorted({h for _, h in scores})
        z = np.array([[scores[l, h] for h in highs] for l in lows])
        norm = Normalize(z.min(), z.max())
        cmap = LinearSegmentedColormap.from_list("panel", ["#f1f7fa", color])
        ax.imshow(z, cmap=cmap, norm=norm, aspect="auto")
        ax.set_title(f"K{k}", loc="left", weight="bold")
        ax.set_xticks(range(len(highs)), [f"{v:.2f}" for v in highs])
        ax.set_yticks(range(len(lows)), [f"{v:.2f}" for v in lows])
        ax.tick_params(length=0, pad=7)
        ax.set(xlabel="상한", ylabel="하한")
        for (i, j), v in np.ndenumerate(z):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    weight="bold" if v == z.max() else "normal",
                    color="white" if norm(v) > .54 else "#163043")
    fig.text(.035, .035, "두 패널은 서로 다른 색상 범위를 사용한다. 각 칸은 동일한 679장의 평가 결과다.", color="#48637c")
    fig.savefig(dest / "trimmed-bounds.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    dest = parser.parse_args().output
    dest.mkdir(parents=True, exist_ok=True)
    style()
    sweep(dest)
    heatmap(dest)

