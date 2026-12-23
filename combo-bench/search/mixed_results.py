"""Check an entire mixed BBOB or YAHPO campaign and summarize paired results by task and mix."""
import argparse
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, median

from analyze import interval

ARMS = ("combo", "vizier")
RECIPES = {"candidate": "mixed", "baseline": "baseline"}


def error_parts(obj, combo, vizier):
    """Split Combo minus Vizier error by averaging both coordinate swap orders."""
    n = obj.categorical
    delta = obj.loss(combo) - obj.loss(vizier)
    crossed = obj.loss(combo[:n] + vizier[n:]) - obj.loss(vizier[:n] + combo[n:])
    return {"category_delta": (delta + crossed) / 2, "real_delta": (delta - crossed) / 2}


def replay(path, task, n, seed, count, metrics, recipe=None, *, combo_only=False, yahpo=None):
    """Recompute incumbents and category distances from a lab fetch directory."""
    from categorical import Mixed

    if yahpo is None:
        obj = Mixed(task, seed, n)
    else:
        from yahpo import Yahpo
        obj = Yahpo(task, n, yahpo)
    combo_only = combo_only or recipe is not None
    initial = obj.loss(obj.center)
    scale = initial - obj.minimum if yahpo is None else None
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    arms = ("combo",) if combo_only else ARMS
    settings = (None, False, False) if combo_only else (75000, True, True)
    if len(rows) != len(arms) * (count - 1):
        raise ValueError(f"Incomplete trace {path}")

    def check(a, b):
        if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"Trace mismatch in {path}: {a} versus {b}")

    incumbents = {}
    for order, arm in enumerate(arms if seed % 2 else reversed(arms)):
        history = {tuple(obj.center)}
        best, point = initial, obj.center
        gaps, distances = [1. if scale is not None else initial], []
        elapsed = 0.
        for trial in range(2, count + 1):
            row = rows[order * (count - 1) + trial - 2]
            if (row["arm"], row["trial"], row["task"], row["categorical"], row["seed"],
                row["eagle_budget"], row["padding"], row["reuse_optimizer"]) != (
                    arm, trial, task, obj.categorical, seed, *settings):
                raise ValueError(f"Unexpected study settings in {path}")
            if recipe and row.get("recipe") != recipe:
                raise ValueError(f"Wrong Combo recipe in {path}")
            check(row["initial"], initial)
            if yahpo is None:
                check(row["minimum"], obj.minimum)
            elif row.get("instance") != n or row["minimum"] is not None:
                raise ValueError(f"Unexpected HPO task or optimum in {path}")
            x = row["x"]
            if (tuple(x) in history) != row["repeated"] or row["ms"] <= 0:
                raise ValueError(f"Invalid repeat or time in {path}")
            if arm == "combo" and (row["repeated"] or not 0 < row["acquisition_evaluations"] <= 448):
                raise ValueError(f"Invalid Combo suggestion in {path}")
            if trial > 25 and yahpo is None:
                distances.append(min(sum(x[j] != y[j] for j in range(n)) for y in history))
            history.add(tuple(x))
            elapsed += row["ms"]
            value = obj.loss(x)
            check(value, row["value"])
            if value < best:
                best, point = value, x
            check(best, row["best"])
            gaps.append((best - obj.minimum) / scale if scale is not None else best)
            if trial in (25, count):
                metric = "error" if yahpo is not None else "gap"
                check(gaps[-1], metrics[f"{arm}.{metric}-{trial}"])
                check(mean(gaps), metrics[f"{arm}.area-{trial}"])
        check(elapsed / 1000, metrics[f"{arm}.seconds"])
        check(count - len(history), metrics[f"{arm}.repeats"])
        incumbents[arm] = point
        if distances:
            # At the continuous optimum only the categorical contribution remains.
            discrete = obj.loss(point[:n] + obj.shift[n:].tolist())
            metrics[f"{arm}.category_gap"] = (discrete - obj.minimum) / scale
            metrics[f"{arm}.real_gap"] = (best - discrete) / scale
            metrics[f"{arm}.nearest_categories"] = mean(distances)
            metrics[f"{arm}.category_revisits"] = distances.count(0)
    if yahpo is not None and not combo_only:
        metrics.update(error_parts(obj, incumbents["combo"], incumbents["vizier"]))


def summarize(request, rows, archive=None, data_root=Path("combo-bench/build/yahpo"), *, aggregate=False):
    p = request["bench"]["request"]["parameters"]
    count = int(p["trials"])
    checkpoints = sorted({25, count})
    study = p["study"]
    if study not in ("mixed", "yahpo") or count < 25:
        raise ValueError("Expected a mixed BBOB or YAHPO campaign with at least 25 trials")
    hpo = study == "yahpo"
    measure = "error" if hpo else "gap"
    configs = request.get("configs", [])
    revisions = p.get("designer") == "combo"
    if revisions:
        refs = {c["label"]: c["ref"] for c in configs}
        if len(configs) != 2 or set(refs) != set(RECIPES) or len(set(refs.values())) != 2:
            raise ValueError("Expected two distinct Combo revisions")
    elif configs and (hpo or len(configs) != 2 or {c["label"]: c["param.recipe"] for c in configs} != RECIPES):
        raise ValueError("Expected paired baseline and mixed recipes")
    arms = tuple(RECIPES) if configs else ARMS
    subjects = p["instance" if hpo else "categorical"].split(",")
    expected = {(f"{study}/{task}/{n}/{seed}/{count}", label) for task, n, seed, label in product(
        p["task"].split(","), subjects, p["seed"].split(","), arms if configs else (None,))}
    paired = defaultdict(dict)
    attempts = {}
    inputs = {}
    groups = defaultdict(list)
    for line in rows:
        record = json.loads(line)
        if record["status"] != "DONE":
            raise ValueError("Incomplete campaign")
        data = record["record"].get("labBench", record["record"])
        case = data["caseId"]
        label = record["arm"] if configs else None
        if data.get("status", "success") != "success" or (case, label) not in expected:
            raise ValueError(f"Failed, duplicate or unplanned case {case}")
        expected.remove((case, label))
        _, task, n, seed, _ = case.split("/")
        metrics = {m["name"]: m["value"] for m in data["metrics"]}
        if len(metrics) != len(data["metrics"]) or not all(map(math.isfinite, metrics.values())):
            raise ValueError(f"Duplicate or invalid measurements in {case}")
        if configs:
            host = record.get("host")
            receipt = record["record"].get("labExecution", {}).get("receiptSha256")
            attempt = host, receipt
            if not host or not receipt or attempts.setdefault(case, attempt) != attempt or record.get("repeat") != 0:
                raise ValueError(f"Unpaired worker attempts or repetitions in {case}")
            if any(not key.startswith("combo.") for key in metrics):
                raise ValueError(f"Invalid Combo measurements in {case}")
        if metrics["combo.repeats"]:
            raise ValueError(f"Repeated Combo point in {case}")
        for arm in (("combo",) if configs else ARMS):
            if metrics[f"{arm}.seconds"] <= 0 or not 0 <= metrics[f"{arm}.repeats"] < count:
                raise ValueError(f"Invalid timing or repeat count in {case}")
            previous = 1.
            for k in checkpoints:
                gap = metrics[f"{arm}.{measure}-{k}"]
                area = metrics[f"{arm}.area-{k}"]
                if not (-1e-12 <= gap <= previous and gap <= area + 1e-12 and area <= 1 + 1e-12):
                    raise ValueError(f"Invalid regret in {case}")
                previous = gap
        if archive is not None:
            directory = archive / "cases" / str(int(record["index"]))
            if configs:
                executed = json.loads((directory / "bench-case.json").read_text())
                frozen = record["problem"]["benchCase"]
                digest = frozen["attributes"]["labInputDigest"]
                if (executed["id"] != case or frozen["id"] != case
                        or (revisions and executed["parameters"].get("designer") != "combo")
                        or (not revisions and executed["parameters"]["recipe"] != RECIPES[label])
                        or not digest or inputs.setdefault(case, digest) != digest
                        or executed["attributes"]["labInputDigest"] != digest):
                    raise ValueError(f"Unexpected executed recipe or inputs for {case}")
            trace = directory / "out/report/trajectory.jsonl"
            replay(trace, task, int(n), int(seed), count, metrics, None if revisions else RECIPES.get(label),
                   combo_only=revisions, yahpo=data_root if hpo else None)
        if configs:
            paired[case].update({key.replace("combo.", label + ".", 1): v for key, v in metrics.items()})
        else:
            groups[task, int(n)].append(metrics)
    if expected:
        raise ValueError(f"Missing {len(expected)} paired rows")
    for case, metrics in sorted(paired.items()):
        _, task, n, _, _ = case.split("/")
        groups[task, int(n)].append(metrics)
    first, reference = arms
    result = {}
    reports = {f"{task}/{n}" if hpo else f"{task}/{5*n}%": pairs
               for (task, n), pairs in sorted(groups.items())}
    if aggregate:
        reports["all"] = [row for pairs in groups.values() for row in pairs]
        for task in p["task"].split(","):
            reports[task] = [row for (name, _), pairs in groups.items() if name == task for row in pairs]
    for name, pairs in reports.items():
        group = {"pairs": len(pairs), "median_speedup": median(
            row[f"{reference}.seconds"] / row[f"{first}.seconds"] for row in pairs)}
        if configs:
            group["median_time_ratio"] = median(row["candidate.seconds"] / row["baseline.seconds"] for row in pairs)
        elif hpo and archive is not None:
            for key in ("category_delta", "real_delta"):
                group[key] = mean(row[key] for row in pairs)
        for arm in arms:
            group[arm] = {"median_seconds": median(row[f"{arm}.seconds"] for row in pairs),
                          "repeats": sum(row[f"{arm}.repeats"] for row in pairs)}
            if archive is not None and count > 25 and not hpo:
                group[arm]["category_revisits"] = sum(row[f"{arm}.category_revisits"] for row in pairs)
                for key in ("category_gap", "real_gap", "nearest_categories"):
                    group[arm][key] = mean(row[f"{arm}.{key}"] for row in pairs)
            for k in checkpoints:
                for metric in (measure, "area"):
                    key = f"{metric}-{k}"
                    group[arm][key] = mean(row[f"{arm}.{key}"] for row in pairs)
        for k in checkpoints:
            for metric in (measure, "area"):
                key = f"{metric}-{k}"
                deltas = [row[f"{first}.{key}"] - row[f"{reference}.{key}"] for row in pairs]
                group[f"wins-{key}"] = sum(d < 0 for d in deltas)
                group[f"ties-{key}"] = deltas.count(0.)
                if configs:
                    group[f"delta-{key}"] = mean(deltas)
                    if "/" in name:
                        group[f"interval-{key}"] = interval(deltas)
        result[name] = group
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--archive", type=Path, help="Replay and check all traces under a lab fetch directory")
    parser.add_argument("--data", type=Path, default=Path("combo-bench/build/yahpo"))
    parser.add_argument("--aggregate", action="store_true", help="Also pool pairs by task and overall")
    args = parser.parse_args()
    with args.cases.open() as stream:
        result = summarize(json.loads(args.request.read_text()), stream, args.archive, args.data,
                           aggregate=args.aggregate)
        print(json.dumps(result, indent=2))
