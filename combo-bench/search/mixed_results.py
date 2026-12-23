"""Check an entire mixed BBOB campaign and summarize paired results by task and mix."""
import argparse
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, median

ARMS = ("combo", "vizier")


def replay(path, task, n, seed, count, metrics):
    """Recompute incumbents and category distances from a lab fetch directory."""
    from categorical import Mixed

    obj = Mixed(task, seed, n)
    initial = obj.loss(obj.center)
    scale = initial - obj.minimum
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != 2 * (count - 1):
        raise ValueError(f"Incomplete trace {path}")

    def check(a, b):
        if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"Trace mismatch in {path}: {a} versus {b}")

    for order, arm in enumerate(ARMS if seed % 2 else reversed(ARMS)):
        history = {tuple(obj.center)}
        best, point = initial, obj.center
        gaps, distances = [1.], []
        elapsed = 0.
        for trial in range(2, count + 1):
            row = rows[order * (count - 1) + trial - 2]
            if (row["arm"], row["trial"], row["task"], row["categorical"], row["seed"],
                row["eagle_budget"], row["padding"], row["reuse_optimizer"]) != (
                    arm, trial, task, n, seed, 75000, True, True):
                raise ValueError(f"Unexpected study settings in {path}")
            check(row["initial"], initial)
            check(row["minimum"], obj.minimum)
            x = row["x"]
            if (tuple(x) in history) != row["repeated"] or row["ms"] <= 0:
                raise ValueError(f"Invalid repeat or time in {path}")
            if arm == "combo" and (row["repeated"] or not 0 < row["acquisition_evaluations"] <= 448):
                raise ValueError(f"Invalid Combo suggestion in {path}")
            if trial > 25:
                distances.append(min(sum(x[j] != y[j] for j in range(n)) for y in history))
            history.add(tuple(x))
            elapsed += row["ms"]
            value = obj.loss(x)
            check(value, row["value"])
            if value < best:
                best, point = value, x
            check(best, row["best"])
            gaps.append((best - obj.minimum) / scale)
            if trial in (25, count):
                check(gaps[-1], metrics[f"{arm}.gap-{trial}"])
                check(mean(gaps), metrics[f"{arm}.area-{trial}"])
        check(elapsed / 1000, metrics[f"{arm}.seconds"])
        check(count - len(history), metrics[f"{arm}.repeats"])
        if distances:
            # At the continuous optimum only the categorical contribution remains.
            discrete = obj.loss(point[:n] + obj.shift[n:].tolist())
            metrics[f"{arm}.category_gap"] = (discrete - obj.minimum) / scale
            metrics[f"{arm}.real_gap"] = (best - discrete) / scale
            metrics[f"{arm}.nearest_categories"] = mean(distances)
            metrics[f"{arm}.category_revisits"] = distances.count(0)


def summarize(request, rows, archive=None):
    p = request["bench"]["request"]["parameters"]
    count = int(p["trials"])
    checkpoints = sorted({25, count})
    if p["study"] != "mixed" or count < 25:
        raise ValueError("Expected a mixed BBOB campaign with at least 25 trials")
    expected = {f"mixed/{task}/{n}/{seed}/{count}" for task, n, seed in product(
        p["task"].split(","), p["categorical"].split(","), p["seed"].split(","))}
    groups = defaultdict(list)
    for line in rows:
        record = json.loads(line)
        if record["status"] != "DONE":
            raise ValueError("Incomplete campaign")
        data = record["record"].get("labBench", record["record"])
        case = data["caseId"]
        if data.get("status", "success") != "success" or case not in expected:
            raise ValueError(f"Failed, duplicate or unplanned case {case}")
        expected.remove(case)
        _, task, n, seed, _ = case.split("/")
        metrics = {m["name"]: m["value"] for m in data["metrics"]}
        if len(metrics) != len(data["metrics"]) or not all(map(math.isfinite, metrics.values())):
            raise ValueError(f"Duplicate or invalid measurements in {case}")
        for arm in ARMS:
            if metrics[f"{arm}.seconds"] <= 0 or not 0 <= metrics[f"{arm}.repeats"] < count:
                raise ValueError(f"Invalid timing or repeat count in {case}")
            previous = 1.
            for k in checkpoints:
                gap = metrics[f"{arm}.gap-{k}"]
                area = metrics[f"{arm}.area-{k}"]
                if not (-1e-12 <= gap <= previous and gap <= area + 1e-12 and area <= 1 + 1e-12):
                    raise ValueError(f"Invalid regret in {case}")
                previous = gap
        if archive is not None:
            trace = archive / "cases" / str(int(record["index"])) / "out/report/trajectory.jsonl"
            replay(trace, task, int(n), int(seed), count, metrics)
        groups[task, int(n)].append(metrics)
    if expected:
        raise ValueError(f"Missing {len(expected)} paired rows")
    result = {}
    for (task, n), pairs in sorted(groups.items()):
        group = {"pairs": len(pairs), "median_speedup": median(
            row["vizier.seconds"] / row["combo.seconds"] for row in pairs)}
        for arm in ARMS:
            group[arm] = {"median_seconds": median(row[f"{arm}.seconds"] for row in pairs),
                          "repeats": sum(row[f"{arm}.repeats"] for row in pairs)}
            if archive is not None and count > 25:
                group[arm]["category_revisits"] = sum(row[f"{arm}.category_revisits"] for row in pairs)
                for key in ("category_gap", "real_gap", "nearest_categories"):
                    group[arm][key] = mean(row[f"{arm}.{key}"] for row in pairs)
            for k in checkpoints:
                for metric in ("gap", "area"):
                    key = f"{metric}-{k}"
                    group[arm][key] = mean(row[f"{arm}.{key}"] for row in pairs)
        for k in checkpoints:
            for metric in ("gap", "area"):
                key = f"{metric}-{k}"
                group[f"wins-{key}"] = sum(row[f"combo.{key}"] < row[f"vizier.{key}"] for row in pairs)
        result[f"{task}/{5*n}%"] = group
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--archive", type=Path, help="Replay and check all traces under a lab fetch directory")
    args = parser.parse_args()
    with args.cases.open() as stream:
        print(json.dumps(summarize(json.loads(args.request.read_text()), stream, args.archive), indent=2))
