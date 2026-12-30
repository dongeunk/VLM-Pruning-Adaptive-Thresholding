"""Validate public aggregates, without using prompts, images or model weights."""
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (64, 128)
METHODS = ("Fixed", "ERank", "AttEntropy", "Laplacian", "Laplacian-Trimmed")
GRID = {i / 10000 for i in range(0, 126, 5) if i != 65}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with (ROOT / "results" / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_normalization():
    common = (0, .25, .50, .75)
    grid84 = set(product((5, 10, 15), common, (1.25, 1.5, 1.75, 2, 2.5, 3, None)))
    grid120 = set(product((0, 5, 10, 15), (*common, .90), (1, 1.05, 1.10, 1.15, 1.20, 1.25)))
    study = read("normalization/grid120-performance-all.csv")
    full = next(r for r in study if r["method"] == "Full")
    scores = {}
    for k in BUDGETS:
        rows = read(f"normalization/ranking-k{k}.csv")
        keys = {(float(r["trim_percent"]), float(r["lower_bound"]),
                 float(r["upper_bound"]) if r["upper_bound"] else None) for r in rows}
        require(len(rows) == 192 and keys == grid84 | grid120, f"grid K{k}")
        last = float("inf")
        for r in rows:
            require(int(r["k"]) == k and float(r["alpha"]) == .01 and float(r["tau_max"]) == .25, r)
            value = float(r["mean_relative"])
            computed = sum(float(r[b]) / float(full[b]) for b in ("POPE", "GQA", "TextVQA")) * 100 / 3
            require(abs(computed - value) < 1e-8 and value <= last + 1e-10, r)
            scores[k, r["method"]] = value
            last = value
    require(len(scores) == 384, "duplicate method")
    for r in read("normalization/fixed1-comparison.csv"):
        require(abs(scores[int(r["k"]), r["method"]] - float(r["mean_relative"])) < 1e-8, r)


def check_sweep():
    rows = read("alpha-sweep/performance.csv")
    points = {(int(r["k"]), float(r["alpha"])): r for r in rows}
    require(len(rows) == 50 and set(points) == set(product(BUDGETS, GRID)), "alpha grid")
    fixed = read("alpha-sweep/fixed-expanded.csv")
    require(len(fixed) == 25 and {float(r["alpha_effective"]) for r in fixed} == GRID, "fixed grid")
    for r in fixed:
        a = float(r["alpha_effective"])
        require(abs(float(r["c"]) * .01 - a) < 1e-12, r)
        for k in BUDGETS:
            require(points[k, a]["Fixed"] == r[f"score{k}"], r)
    policies = read("alpha-sweep/policies.csv")
    index = {(r["evaluation"], r["method"], int(r["budget_specific"])) for r in policies}
    require(len(policies) == 20 and index == set(product(("posthoc", "oof"), METHODS, (0, 1))), "policies")
    shifts = 0
    for r in policies:
        method = r["method"]
        specific = int(r["budget_specific"])
        posthoc = r["evaluation"] == "posthoc"
        require(int(r["image_adaptive"]) == (method != "Fixed"), r)
        chosen = {k: list(map(float, r[f"alpha{k}"].split("/"))) for k in BUDGETS}
        for k, seq in chosen.items():
            require(len(seq) == (1 if posthoc else 5) and set(seq) <= GRID, r)
            if posthoc:
                require(points[k, seq[0]][method] == r[f"score{k}"], r)
                if specific:
                    require(float(r[f"score{k}"]) == max(float(points[k, a][method]) for a in GRID), r)
        avg = sum(float(r[f"score{k}"]) for k in BUDGETS) / 2
        require(abs(avg - float(r["average"])) <= .001001, r)
        if not specific:
            require(chosen[64] == chosen[128], r)
            if posthoc:
                best = max(sum(float(points[k, a][method]) for k in BUDGETS) / 2 for a in GRID)
                require(best - avg <= .001001, r)
        elif not posthoc:
            shifts += sum(x > y for x, y in zip(chosen[64], chosen[128]))
    require(shifts == 24, "expected 24 of 25 fold-level alpha pairs")


if __name__ == "__main__":
    manifest = json.loads((ROOT / "results/FOLLOWUP_SHA256.json").read_text(encoding="utf-8"))
    for name, digest in manifest.items():
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    check_normalization()
    check_sweep()
    print(f"PASS: {len(manifest)} CSVs, 192 settings x 2 budgets, 25 alphas x 5 methods, 20 policy rows")
