"""Recompute latent losses from lab loop traces and check the returned unit-box points."""
import argparse
import collections
import csv
import json
import math
from pathlib import Path


def latent(family, point):
    d = len(point)
    delta = [x - (j % 2 if family == "boundary" else 0.17 + 0.66 * j / (d - 1))
             for j, x in enumerate(point)]
    if family == "sparse":
        delta = delta[:2]
    values = []
    for i, t in enumerate(delta):
        if family == "rotated":
            loss = t * t + 5.0 * (t - delta[(i + 1) % d]) ** 2
        elif family == "multimodal":
            loss = t * t + 0.08 * math.sin(7 * math.pi * t) ** 2
        elif family == "plateau":
            loss = math.floor(abs(t) * 8) / 8
        else:
            loss = t * t
        values.append(loss)
    return sum(values) / len(values)


def verify_case(report, case, metrics):
    p = case["parameters"]
    if p["phase"] != "loop":
        raise ValueError("This audit expects study traces")
    initial = report / "initial.csv"
    history = []
    if initial.exists():
        history = [tuple(map(float, line.split(";"))) for line in initial.read_text().splitlines()]
        if len(history) != int(p["history"]) or any(
                len(x) != int(p["dimensions"]) or not all(0 <= v <= 1 for v in x) for x in history):
            raise ValueError(f"Bad initial design for {case['id']}")
    elif "seeded" in p["arms"].split(","):
        raise ValueError(f"Missing initial design for {case['id']}")
    baseline = min((latent(p["workloads"], x) for x in history), default=math.inf)
    for arm in p["arms"].split(","):
        seen = set(history)
        duplicates = 0
        with (report / f"{arm}.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != int(p["budget"]):
            raise ValueError(f"{case['id']}/{arm} has an incomplete trace")
        best = baseline
        area = 0.0
        for step, row in enumerate(rows, 1):
            point = tuple(map(float, row["coordinates"].split(";")))
            if (len(point) != int(p["dimensions"]) or not all(0 <= x <= 1 for x in point)
                    or int(row["step"]) != step):
                raise ValueError(f"Bad point or step {step} in {case['id']}/{arm}")
            loss = latent(p["workloads"], point)
            # The first reported incumbent also includes the initial design.
            expected = min(best, loss)
            best = float(row["best"])
            if (not math.isclose(loss, float(row["value"]), abs_tol=1e-12)
                    or not 0 <= best <= loss + 1e-12
                    or (history or step > 1) and not math.isclose(best, expected, abs_tol=1e-12)):
                raise ValueError(f"Bad loss or incumbent at {case['id']}/{arm}/{step}")
            area += best / max(baseline, 1e-9)
            if step in (25, 50, 100) and best != metrics[f"{arm}.regret-{step}"]:
                raise ValueError(f"Wrong regret at {case['id']}/{arm}/{step}")
            duplicates += int(point in seen)
            seen.add(point)
        if history and not math.isclose(area / len(rows), metrics[f"{arm}.area"], abs_tol=1e-12):
            raise ValueError(f"Wrong normalized area for {case['id']}/{arm}")
        if best != metrics[f"{arm}.regret"] or int(rows[-1]["scored"]) != metrics[f"{arm}.evaluations"]:
            raise ValueError(f"Trace disagrees with final metrics in {case['id']}/{arm}")
        yield arm, len(rows), duplicates


def audit(snapshot, directory):
    totals = collections.Counter()
    duplicates = collections.Counter()
    for line in snapshot:
        envelope = json.loads(line)
        if envelope["status"] != "DONE":
            raise ValueError("Incomplete campaign")
        report = directory / "cases" / str(envelope["index"]) / "out" / "report"
        case = envelope["problem"]["benchCase"]
        result = envelope["record"]
        metrics = {m["name"]: m["value"] for m in result.get("labBench", result)["metrics"]}
        for arm, n, repeats in verify_case(report, case, metrics):
            totals[arm] += n
            duplicates[arm] += repeats
    return {"returned_points": totals, "repeated_binary64_points": duplicates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    with args.snapshot.open() as stream:
        print(json.dumps(audit(stream, args.directory), indent=2))
