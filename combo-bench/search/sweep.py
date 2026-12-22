"""Generate local fixed-work, soft deadline, and history probes with the installed bench CLI."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys


DENSE = "multistart,population,uniform"


def experiments(suite):
    if suite == "counts":
        for d in (2, 8, 16, 32):
            for scores in (450, 2000, 10000):
                yield f"d{d}-n{scores}", dict(workloads="pilot", dimensions=d, scores=scores,
                                             arms=DENSE, warmup=2, samples=7)
    if suite == "deadlines":
        for ms in (10, 100, 1000):
            yield f"deadline-{ms}", {"workloads": "pilot", "arms": DENSE, "scores": 75000,
                                     "warmup": 1, "samples": 3, "deadline-ms": ms}
    if suite == "history":
        for n in (8, 32, 128, 512):
            yield f"history-{n}", dict(workloads="smooth", history=n, anchors="true",
                                       arms="general,multistart,population")
    if suite == "strategies":
        for population, width in ((16, 32), (32, 32), (64, 32), (32, 8), (32, 64)):
            yield f"population-{population}-{width}", dict(workloads="pilot", arms="population",
                population=population, width=width, scores=2000, samples=5, warmup=2)
    if suite == "study":
        for model in ("gp-ucb", "forest-ei"):
            yield model, dict(workloads="noisy", phase="loop", model=model, arms="general,multistart,population",
                              batch=4, budget=9, recommend="true")


def execute(cli, dest, name, options):
    request = dest / f"{name}.json"
    parameters = dict(study="search", dimensions="8", seeds="0")
    parameters.update({k: str(v) for k, v in options.items()})
    request.write_text(json.dumps({"parameters": parameters}, indent=2))
    case, = json.loads(subprocess.check_output([cli, "plan", request]))["cases"]
    planned = dest / f"{name}-case.json"
    planned.write_text(json.dumps(case, indent=2))
    target = dest / name
    subprocess.run([cli, "run", planned, target], check=True)
    data = json.loads((target / "result.json").read_text())
    if data["status"] != "success" or data["caseId"] != case["id"]:
        raise ValueError(f"{name} failed or returned the wrong case")
    print(name, json.dumps({m["name"]: m["value"] for m in data["metrics"]}), flush=True)
    return target / "report"


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    for name, options in experiments(args.suite):
        report = execute(args.cli, args.output, name, options)
        if args.suite != "counts":
            continue
        scores = options["scores"]
        for arm in DENSE.split(","):
            with (report / f"{arm}.csv").open() as stream:
                cumulative = [int(r["scored"]) for r in csv.DictReader(stream)]
            if cumulative != [scores * (i + 1) for i in range(options["samples"])]:
                raise ValueError(f"{name}/{arm} fell short of its score budget")
        if args.eagle:
            with (args.output / f"{name}-eagle.csv").open("x") as output:
                subprocess.run([sys.executable, Path(__file__).with_name("eagle.py"), report,
                                str(options["dimensions"]), "--budgets", str(scores)], stdout=output, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["counts", "deadlines", "history", "strategies", "study"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--cli", type=Path, default=Path(__file__).resolve().parents[1]
                        / "build/install/combo-bench/bin/combo-bench")
    parser.add_argument("--eagle", action="store_true", help="run the optional reference for the counts suite")
    main(parser.parse_args())
