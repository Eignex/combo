"""Compare complete Vizier GP-UCB-PE suggestions with seeded Combo GP/EI reports."""
import argparse
import csv
import json
from pathlib import Path
import time

import attr
import jax
import numpy as np
from vizier import algorithms as vza
from vizier import pyvizier as vz
from vizier._src.algorithms.designers import gp_ucb_pe
from vizier.pyvizier.converters import padding

jax.config.update("jax_enable_x64", True)


def loss(x, family):
    d = len(x)
    delta = [v - (0.17 + 0.66 * j / (d - 1)) for j, v in enumerate(x)]
    return sum(t * t + (5 * (t - delta[(j + 1) % d]) ** 2 if family == "rotated" else 0)
               for j, t in enumerate(delta)) / d


def read_report(report):
    with (report / "runtime.txt").open() as stream:
        p = dict(item.split("=", 1) for item in stream.readline().strip().strip("{}").split(", "))
    family = p["workloads"]
    if (p["phase"], p["model"], p["batch"]) != ("loop", "gp-ei", "1") or family not in ("smooth", "rotated"):
        raise ValueError("Expected a single-point GP/EI loop on smooth or rotated")
    d, steps, scores, seed = map(int, (p["dimensions"], p["budget"], p["scores"], p["seeds"]))
    initial = np.loadtxt(report / "initial.csv", delimiter=";", ndmin=2)
    if initial.shape != (int(p["history"]), d) or not np.all((initial >= 0) & (initial <= 1)):
        raise ValueError("Invalid initial design")
    initial = initial.tolist()
    with (report / "seeded.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != steps:
        raise ValueError("Incomplete Combo trajectory")
    best = min(loss(x, family) for x in initial)
    seen = set(map(tuple, initial))
    for step, row in enumerate(rows, 1):
        if int(row["step"]) != step or int(row["scored"]) != step * scores:
            raise ValueError("Unexpected Combo evaluation count")
        x = tuple(map(float, row["coordinates"].split(";")))
        if len(x) != d or not all(0 <= v <= 1 for v in x) or x in seen:
            raise ValueError("Invalid or repeated Combo point")
        seen.add(x)
        value = loss(x, family)
        best = min(best, value)
        np.testing.assert_allclose([value, best], [float(row["value"]), float(row["best"])], atol=1e-12, rtol=0)
    return family, d, seed, initial, rows


def designer_options(scores, pad, optimizers, space_key):
    """Reuse only stateless acquisition optimizers for identical parameter schemas."""
    bandit = gp_ucb_pe.VizierGPUCBPEBandit
    options = {}
    if pad:
        options["padding_schedule"] = padding.PaddingSchedule(num_trials=padding.PaddingType.POWERS_OF_2)
    factory = attr.evolve(bandit.default_acquisition_optimizer_factory, max_evaluations=scores)
    if optimizers is not None:
        # Only the stateless optimizer is shared. Each invocation initializes a new population.
        def shared(converter):
            key = (space_key, scores, pad)
            if key not in optimizers:
                optimizers[key] = factory(converter)
            return optimizers[key]
        options["acquisition_optimizer_factory"] = shared
    elif scores != bandit.default_acquisition_optimizer_factory.max_evaluations:
        options["acquisition_optimizer_factory"] = factory
    return options


def compare(report, scores, pad, optimizers):
    family, d, seed, initial, rows = read_report(report)
    problem = vz.ProblemStatement()
    for j in range(d):
        problem.search_space.root.add_float_param(f"x{j}", 0.0, 1.0)
    problem.metric_information.append(vz.MetricInformation(name="reward", goal=vz.ObjectiveMetricGoal.MAXIMIZE))
    options = designer_options(scores, pad, optimizers, ("box", d))
    designer = gp_ucb_pe.VizierGPUCBPEBandit(problem, rng=jax.random.PRNGKey(seed), **options)

    def complete(x, trial_id):
        trial = vz.Trial(parameters={f"x{j}": v for j, v in enumerate(x)}, id=trial_id)
        trial.complete(vz.Measurement(metrics={"reward": -loss(x, family)}))
        return trial

    designer.update(vza.CompletedTrials([complete(x, i) for i, x in enumerate(initial, 1)]), vza.ActiveTrials())
    seen = set(map(tuple, initial))
    baseline = best = min(loss(x, family) for x in initial)
    previous_ms = 0.0
    for step, row in enumerate(rows, 1):
        start = time.perf_counter()
        suggestion = designer.suggest(1)[0]
        x = [suggestion.parameters[f"x{j}"].value for j in range(d)]
        jax.effects_barrier()
        elapsed_ms = 1000 * (time.perf_counter() - start)
        if not all(0 <= v <= 1 for v in x):
            raise ValueError("Invalid Vizier point")
        designer.update(vza.CompletedTrials([complete(x, len(initial) + step)]), vza.ActiveTrials())
        best = min(best, loss(x, family))
        combo_ms = float(row["cumulative_ms"])
        yield dict(family=family, dimensions=d, seed=seed, step=step, initial=baseline,
                   combo_best=float(row["best"]), combo_ms=combo_ms - previous_ms,
                   vizier_best=best, vizier_ms=elapsed_ms, vizier_point=x, repeated=tuple(x) in seen,
                   eagle_budget=scores, padding=pad, reuse_optimizer=optimizers is not None)
        seen.add(tuple(x))
        previous_ms = combo_ms


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--scores", type=int, default=75000)
    parser.add_argument("--pad", action="store_true", help="Pad trial counts to powers of two")
    parser.add_argument("--reuse-optimizer", action="store_true", help="Reuse Eagle objects across identical boxes")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.scores <= 0 or args.scores % 25:
        parser.error("Eagle budgets must be positive multiples of 25")
    cache = {} if args.reuse_optimizer else None
    with args.output.open("x") as output:
        for path in args.reports:
            for record in compare(path, args.scores, args.pad, cache):
                print(json.dumps(record, allow_nan=False), file=output, flush=True)
