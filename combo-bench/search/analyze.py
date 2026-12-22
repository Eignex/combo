"""Analyze complete paired rows from 'lab cases JOB --json' against the frozen request."""
import argparse
import collections
import itertools
import json
import math
import random
import statistics
from pathlib import Path


def read_rows(request, snapshot):
    params = request["bench"]["request"]["parameters"]
    arms = params["arms"].split(",")
    if len(arms) < 2 or arms[0] != "general" or len(set(arms)) != len(arms):
        raise ValueError("Expected general followed by distinct candidate strategies")
    expected = set(itertools.product(
        params["workloads"].split(","), params["dimensions"].split(","),
        params["seeds"].split(","), map(str, range(1, int(params.get("repetitions", 1)) + 1)),
    ))
    results = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in snapshot:
        if not line.strip():
            continue
        envelope = json.loads(line)
        if envelope["status"] != "DONE":
            raise ValueError("Incomplete campaign. Resolve failed or missing rows before selecting an arm.")
        record = envelope["record"]
        result = record.get("labBench", record)
        if result.get("status", "success") != "success":
            raise ValueError("Unsuccessful benchmark row")
        study, phase, family, model, dim, n, seed, rep = result["caseId"].split("/")
        default_model = "gp-ei" if phase == "loop" else "gp-ucb"
        if (study != "search" or phase != params["phase"] or model != params.get("model", default_model)
                or n != "n" + params.get("history", "8" if phase == "loop" else "32")):
            raise ValueError("Wrong study, phase, history or model")
        case = envelope.get("problem", {}).get("benchCase")
        if case is not None:
            variable = {"workloads", "dimensions", "seeds", "repetitions", "memory-mib", "timeout-seconds"}
            fixed = {k: v for k, v in params.items() if k not in variable}
            fixed.update(workloads=family, dimensions=dim.removeprefix("d"), seeds=seed, repetitions=rep)
            if case["id"] != result["caseId"] or any(case["parameters"].get(k) != v for k, v in fixed.items()):
                raise ValueError("Worker case differs from the frozen request")
        identity = (family, dim.removeprefix("d"), seed, rep)
        if identity not in expected:
            raise ValueError(f"Unmatched or duplicate row {identity}")
        expected.remove(identity)
        metrics = {m["name"]: m["value"] for m in result["metrics"]}
        if len(metrics) != len(result["metrics"]) or not all(map(math.isfinite, metrics.values())):
            raise ValueError("Duplicate or nonfinite measurements")
        if {k.split(".")[0] for k in metrics} != set(arms):
            raise ValueError("Missing or unexpected strategies")
        required = {"median-ms", "p95-ms", "bytes-per-call"}
        if phase == "loop":
            required.update(("area", "regret"))
            required.update(f"regret-{k}" for k in (25, 50, 100) if int(params["budget"]) >= k)
        else:
            required.add("score")
        if any(f"{arm}.{m}" not in metrics for m in required for arm in arms):
            raise ValueError("Incomplete paired measurements")
        results[family, dim][seed].append(metrics)
    if expected:
        raise ValueError(f"Missing {len(expected)} paired rows")
    return results, arms


def interval(values):
    rng = random.Random(73843)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(5000))
    return means[124], means[4874]


def summarize(request, snapshot):
    rows, arms = read_rows(request, snapshot)
    params = request["bench"]["request"]["parameters"]
    report = compare(rows, params, arms[1:], "general")
    output = {"groups": report}
    if params["phase"] == "loop":
        seeded = request.get("name") in {"combo-search-seeded-screen", "combo-search-seeded-confirm"}
        if seeded:
            if arms != ["general", "multistart", "seeded"]:
                raise ValueError("Expected both paired references for the seeded study")
            candidate = "seeded"
            output["vs_multistart"] = compare(rows, params, [candidate], "multistart")
        else:
            candidate = min(arms[1:], key=lambda arm: statistics.fmean(g[arm]["mean_delta"] for g in report.values()))
        output["candidate"] = candidate
        output["qualifying"] = [name for name, g in report.items()
                                if g[candidate]["seeds"] >= 10 and g[candidate]["mean_delta"] <= 0.02
                                and g[candidate]["p95_ratio"] <= 1.10]
        if (len(arms) == 2 or seeded) and int(params["budget"]) == 100:
            output["confirmed"] = [name for name in output["qualifying"]
                                   if report[name][candidate]["seeds"] >= 30
                                   and report[name][candidate]["area_ci95"][1] < 0.02]
    return output


def compare(rows, params, candidates, baseline):
    loop = params["phase"] == "loop"
    report = {}
    for (family, dim), seeds in sorted(rows.items()):
        results = report[f"{family}/{dim}"] = {}
        for arm in candidates:
            def paired(metric, ratio=False):
                def difference(row):
                    a, b = row[f"{arm}.{metric}"], row[f"{baseline}.{metric}"]
                    return a / b if ratio else a - b
                return [statistics.fmean(map(difference, seeds[k])) for k in sorted(seeds)]
            effect = paired("area" if loop else "score")
            stats = results[arm] = {
                "seeds": len(seeds),
                "mean_delta": statistics.fmean(effect),
                "p95_ratio": statistics.median(paired("p95-ms", True)),
                "speedup": 1 / statistics.median(paired("median-ms", True)),
                "allocation_ratio": statistics.median(paired("bytes-per-call", True)),
            }
            if loop:
                stats["area_ci95"] = interval(effect)
                if all(f"{arm}.hit-target" in row for reps in seeds.values() for row in reps):
                    stats["hit_rate_delta"] = statistics.fmean(paired("hit-target"))
                    both = []
                    for reps in seeds.values():
                        ratios = [r[f"{arm}.target-ms"] / r[f"{baseline}.target-ms"] for r in reps
                                  if f"{arm}.target-ms" in r and f"{baseline}.target-ms" in r]
                        if ratios:
                            both.append(statistics.fmean(ratios))
                    stats["paired_target_hits"] = len(both)
                    if both:
                        stats["target_ms_ratio_when_both_hit"] = statistics.median(both)
                stats["final_regret_delta"] = statistics.fmean(paired("regret"))
                for at in (25, 50, 100):
                    if int(params["budget"]) >= at:
                        stats[f"regret_delta_{at}"] = statistics.fmean(paired(f"regret-{at}"))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--confirmation", type=Path, help="write the qualifying subset of the held-out campaign")
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    with args.snapshot.open() as stream:
        result = summarize(request, stream)
    print(json.dumps(result, indent=2))
    if args.confirmation:
        seeded = request["name"] == "combo-search-seeded-screen"
        if not (seeded or request["name"] == "combo-search-screen") or not result.get("qualifying"):
            raise SystemExit("No qualifying screening decision")
        filename = "search-seeded-confirm.json" if seeded else "search-confirm.json"
        template = Path(__file__).resolve().parents[1] / "lab/campaigns" / filename
        campaign = json.loads(template.read_text())
        campaign["base"]["ref"] = request["base"]["ref"]
        p = campaign["bench"]["request"]["parameters"]
        if not seeded:
            p["arms"] = "general," + result["candidate"]
        if set(p["seeds"].split(",")) & set(request["bench"]["request"]["parameters"]["seeds"].split(",")):
            raise ValueError("Screening and confirmation histories overlap")
        p["workloads"] = ",".join(g.split("/")[0] for g in result["qualifying"])
        with args.confirmation.open("x") as stream:
            json.dump(campaign, stream, indent=2)
            stream.write("\n")
