"""Check the six Grid30 exports directly. No GPU, model, or third-party modules."""
import csv
import math
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from statistics import mean, median, stdev

RESULTS = Path(__file__).resolve().parents[1] / "results"
ROOT = RESULTS / "matched-grid30"
METHODS = ("ERank-Mean", "AttEntropy-Mean", "Laplacian-Mean", "Laplacian-Trimmed")
TRIM = METHODS[-1]
BOUNDS = list(product((0, .25, .50, .75, .90), (1, 1.05, 1.10, 1.15, 1.20, 1.25)))
CORE = [b for b in BOUNDS if b[0] <= .25 and b[1] <= 1.05]
AXES = {"64": "K64", "128": "K128", "average": "average"}
METRICS = ("POPE", "GQA", "TextVQA", "mean_relative")


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, context):
    if not ok:
        raise ValueError(context)


def close(x, y, context):
    require(math.isclose(float(x), float(y), abs_tol=1e-9, rel_tol=0),
            f"{context}: {x} != {y}")


def bounds(row):
    return float(row["lower_bound"]), float(row["upper_bound"])


def rankings():
    with (RESULTS / "normalization/grid120-performance-all.csv").open(encoding="utf-8-sig") as f:
        full = next(row for row in csv.DictReader(f) if row["method"] == "Full")
    reference = None
    for label in AXES.values():
        rows = read(f"ranking-{label.lower()}.csv")
        values = [float(r[label + "_mean_relative"]) for r in rows]
        require(values == sorted(values, reverse=True), label)
        index = {}
        for row, value in zip(rows, values):
            key = row["method"], bounds(row)
            rank = 1 + sum(v > value for v in values)
            require(int(row.pop("rank")) == rank and key not in index, key)
            index[key] = row
        require(set(index) == set(product(METHODS, BOUNDS)), "missing settings")
        if reference is not None:
            require(reference == index, "ranking exports disagree")
        reference = index
    for (method, (lo, hi)), r in reference.items():
        sid = f"{method}|L{lo:.2f}|U{hi:.2f}"
        require(r["setting_id"] == sid, sid)
        close(r["alpha"], .01, sid)
        close(r["tau_max"], .25, sid)
        close(r["trim_percent"], 10 if method == TRIM else 0, sid)
        for k in ("K64", "K128"):
            rel = 100 * mean(float(r[k + "_" + m]) / float(full[m]) for m in METRICS[:3])
            close(rel, r[k + "_mean_relative"], sid)
        for m in METRICS:
            for prefix in ("", "delta_baseline_"):
                suffix = "_" + prefix + m
                close(r["average" + suffix], mean(float(r[k + suffix]) for k in ("K64", "K128")), sid)
    return reference


def score(grid, k, method, bound):
    return float(grid[method, bound][AXES[k] + "_mean_relative"])


def check_core_and_pairs(grid):
    core = read("core4-analysis.csv")
    require(len(core) == 48 and {(r["k"], r["method"], bounds(r)) for r in core}
            == set(product(AXES, METHODS, CORE)), "core4 coverage")
    for r in core:
        k, b = r["k"], bounds(r)
        source = grid[r["method"], b]
        require(source["setting_id"] == r["setting_id"], r)
        for metric in METRICS:
            for prefix in ("", "delta_baseline_"):
                close(r[prefix + metric], source[AXES[k] + "_" + prefix + metric], r["setting_id"])
        rank = 1 + sum(score(grid, k, m, b) > float(r["mean_relative"]) for m in METHODS)
        require(rank == int(r["rank"]), r)
    pairs = read("pairwise-win-rates.csv")
    keys = {(r["k"], frozenset((r["method_a"], r["method_b"]))) for r in pairs}
    require(len(pairs) == 18 and keys == set(product(AXES, map(frozenset, combinations(METHODS, 2)))),
            "pair coverage")
    for r in pairs:
        k, a, b = r["k"], r["method_a"], r["method_b"]
        d = [score(grid, k, a, x) - score(grid, k, b, x) for x in BOUNDS]
        counts = (sum(v > 0 for v in d), d.count(0), sum(v < 0 for v in d))
        require(counts == tuple(int(r[c]) for c in ("wins", "ties", "losses")), r)
        close(r["win_rate"], counts[0] / len(d), r)
        for field, func in zip(("mean", "median", "min", "max", "std"), (mean, median, min, max, stdev)):
            close(r[field + "_delta"], func(d), field)


def check_intervals(grid):
    # Audit reported intervals; aggregate CSVs cannot regenerate image-level resamples.
    rows = read("bootstrap-results.csv")
    sizes = Counter(r["family"] for r in rows)
    require(sizes == {"primary-all": 9, "primary-core": 9, "secondary-setting": 540,
                      "secondary-benchmark": 216, "secondary-factor": 288, "secondary-region": 30},
            sizes)
    checked = set()
    for r in rows:
        family, k, a, b = r["family"], r["k"], r["method_a"], r["method_b"]
        require(int(r["draws"]) == 10000 and int(r["family_size"]) == sizes[family], family)
        lo, hi = float(r["simultaneous_low"]), float(r["simultaneous_high"])
        require(lo <= 0 <= hi and r["significant"] == "False", r)
        require(lo <= float(r["delta"]) <= hi and float(r["low"]) <= float(r["high"]), r)
        if family in ("primary-all", "primary-core"):
            cells = BOUNDS if family == "primary-all" else CORE
        elif family == "secondary-setting":
            cells = [x for x in BOUNDS if f"L{x[0]:.2f}|U{x[1]:.2f}" == r["region"]]
            require(len(cells) == 1, r)
        else:
            continue
        key = (family, k, a, b, r["region"])
        require(key not in checked, key)
        checked.add(key)
        close(r["delta"], mean(score(grid, k, a, x) - score(grid, k, b, x) for x in cells), key)
    print(f"{len(checked)} contrasts recomputed; {len(rows)} reported simultaneous CIs include zero")


def table(grid, k):
    lines = ["| 하한 | 상한 | ERank | AttEntropy | Laplacian | Trimmed | 두 지표 대비 차이 (%p) |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for bound in BOUNDS:
        scores = [score(grid, k, m, bound) for m in METHODS]
        gap = scores[-1] - max(scores[:2])
        cells = [f"{x:.2f}" for x in bound]
        cells += [f"**{x:.3f}**" if x == max(scores) else f"{x:.3f}" for x in scores]
        cells += [f"{gap:+.3f}" if gap else "0.000"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    grid = rankings()
    check_core_and_pairs(grid)
    check_intervals(grid)
    doc = (ROOT / "README.md").read_text(encoding="utf-8")
    wins = {}
    for k in AXES:
        require(table(grid, k) in doc, "stale table " + k)
        wins[k] = {x for x in BOUNDS if score(grid, k, TRIM, x) >
                   max(score(grid, k, m, x) for m in METHODS[:2])}
        first = sum(score(grid, k, TRIM, x) > max(score(grid, k, m, x) for m in METHODS[:3])
                    for x in BOUNDS)
        print(f"{AXES[k]}: above ERank and AttEntropy {len(wins[k])}/30; sole first {first}/30")
        for m in METHODS:
            print(f"  {m}: {mean(score(grid, k, m, x) for x in BOUNDS):.6f}%")
    require([len(wins[k]) for k in AXES] == [1, 21, 14], "strict wins")
    require(wins["64"] & wins["128"] == {(.9, 1)}, "both budgets")
    print("PASS: 120 settings, 48 core rows, 18 pairwise summaries, 3 published tables")


if __name__ == "__main__":
    main()
