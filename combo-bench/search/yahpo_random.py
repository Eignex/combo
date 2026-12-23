"""Estimate expected error from equal-budget uniform search on each YAHPO slice."""
import argparse
import json
from pathlib import Path
import random
from statistics import mean

from yahpo import Yahpo


def reference(model, trials, runs, seed):
    if trials < 2 or runs < 1:
        raise ValueError("Expected at least two trials and a positive run count")
    center = model.loss(model.center)
    finals, areas = [], []
    for i in range(runs):
        rng = random.Random(seed + i)
        best = center
        total = center
        for _ in range(trials - 1):
            point = [rng.randrange(model.k) for _ in model.labels] + [rng.uniform(-5., 5.) for _ in model.reals]
            best = min(best, model.loss(point))
            total += best
        finals.append(best)
        areas.append(total / trials)
    return {"center": center, "error": mean(finals), "area": mean(areas)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--data", type=Path, default=Path("combo-bench/build/yahpo"))
    parser.add_argument("--runs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=10000)
    args = parser.parse_args()
    p = json.loads(args.request.read_text())["bench"]["request"]["parameters"]
    if p["study"] != "yahpo":
        parser.error("Expected a YAHPO campaign")
    results = {f"{task}/{instance}": reference(Yahpo(task, instance, args.data), int(p["trials"]), args.runs, args.seed)
               for task in p["task"].split(",") for instance in p["instance"].split(",")}
    print(json.dumps(results, indent=2))
