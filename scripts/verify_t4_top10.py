"""Recompute the T4 Top-10 latency table and cache checks using only Python's standard library."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

RESULTS = Path(__file__).resolve().parents[1] / "results" / "t4-top10"
# Keep the original keys for CSV and JSON lookup.
MODELS = {"diff": "轻量图文同款分类器", "qwen": "Qwen3-VL-Reranker-2B LoRA"}
QUERIES = range(64)
CANDIDATES = range(1, 11)


def read_csv(name, keys):
    rows = {}
    with (RESULTS / name).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["model"], *(int(row[field]) for field in keys))
            if key in rows:
                raise ValueError(f"{name}: duplicate {key}")
            rows[key] = row
    return rows


def latency(values):
    ordered = sorted(values)
    lo, fraction = divmod((len(ordered) - 1) * 95, 100)
    p95 = ordered[lo] + (ordered[lo + 1] - ordered[lo]) * fraction / 100
    return dict(mean=mean(values), p50=median(values), p95=p95, min=min(values), max=max(values))


def consistency(rows, threshold):
    decisions = top1 = orders = 0
    errors = []
    for i in QUERIES:
        direct, cached = [], []
        for rank in CANDIDATES:
            row = rows[i, rank]
            scores = [float(row[f"cached_{j}"]) for j in (1, 2, 3)]
            if len(set(scores)) != 1 or float(row["threshold"]) != threshold:
                raise ValueError(f"Check repeated scores and threshold at {(i, rank)}")
            x, y = float(row["direct_score"]), scores[0]
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError(f"Invalid score at {(i, rank)}")
            errors.append(abs(x - y))
            decisions += (x >= threshold) != (y >= threshold)
            direct.append(x)
            cached.append(y)
        # Python's stable sort preserves recall order for equal scores.
        a = sorted(range(len(direct)), key=direct.__getitem__, reverse=True)
        b = sorted(range(len(cached)), key=cached.__getitem__, reverse=True)
        top1 += a[0] != b[0]
        orders += a != b
    return dict(decision_changes=decisions, top1_changes=top1, order_changes=orders,
                max_abs=max(errors), mean_abs=mean(errors), exact_pairs=errors.count(0))


def check(actual, expected):
    for key, value in actual.items():
        if not math.isclose(value, expected[key], abs_tol=1e-10):
            raise ValueError(f"{key}: calculated {value}, recorded {expected[key]}")


def main():
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    if (summary["n"], summary["k"], summary["repeats"], summary["unit"]) != (
            len(QUERIES), len(CANDIDATES), 3, "ms"):
        raise ValueError("Summary protocol does not match the published experiment")
    times = read_csv("timings.csv", ["index"])
    pairs = read_csv("validation.csv", ["index", "candidate_rank"])
    if set(times) != {(m, i) for m in MODELS for i in QUERIES}:
        raise ValueError("Expected one timing row per query and model")
    if set(pairs) != {(m, i, j) for m in MODELS for i in QUERIES for j in CANDIDATES}:
        raise ValueError("Expected ten candidate scores per query and model")

    stats = {}
    query_count = len(QUERIES)
    pair_count = query_count * len(CANDIDATES)
    for model in MODELS:
        target = summary["models"][model]
        medians = []
        for i in QUERIES:
            row = times[model, i]
            trials = [float(row[key]) for key in ("ms1", "ms2", "ms3")]
            if not all(math.isfinite(x) and x > 0 for x in trials) or median(trials) != float(row["median_ms"]):
                raise ValueError(f"Invalid timing for {model}, query {i}")
            medians.append(median(trials))
        stats[model] = latency(medians)
        check(stats[model], target["ms"])
        subset = {(i, j): pairs[model, i, j] for i in QUERIES for j in CANDIDATES}
        changes = consistency(subset, target["threshold"])
        if len(target["direct_comparisons"]) != summary["repeats"]:
            raise ValueError(f"Expected one comparison per repeat for {model}")
        for comparison in target["direct_comparisons"]:
            check(changes, comparison)
        values = {key: round(value, 2) for key, value in stats[model].items()}
        print(MODELS[model], "单查询精排耗时（ms）", values)
        print(f"  与即时重算相比：判定变化 {changes['decision_changes']}/{pair_count} 对，"
              f"首位变化 {changes['top1_changes']}/{query_count} 条，完整排序变化 {changes['order_changes']}/{query_count} 条，"
              f"最大绝对分差 {changes['max_abs']:.6f}")
    ratios = {key: stats["qwen"][key] / value for key, value in stats["diff"].items()}
    check(ratios, summary["qwen_over_diff"])
    gaps = {key: stats["qwen"][key] - value for key, value in stats["diff"].items()}
    check(gaps, summary["qwen_minus_diff_ms"])
    print(f"Qwen 精排耗时中位数是同款分类器的 {ratios['p50']:.2f} 倍")


if __name__ == "__main__":
    main()
