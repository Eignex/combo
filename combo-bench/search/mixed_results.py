"""Check an entire mixed BBOB campaign and summarize paired results by task and mix."""
import argparse
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, median

ARMS = ("combo", "vizier")


def summarize(request, rows):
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
    args = parser.parse_args()
    with args.cases.open() as stream:
        print(json.dumps(summarize(json.loads(args.request.read_text()), stream), indent=2))
