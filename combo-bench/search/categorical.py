"""Pair Combo GP/EI and Vizier GP-UCB-PE on Vizier's categorical simulators."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import jax
import numpy as np
from vizier import algorithms as vza, pyvizier as vz
from vizier._src.algorithms.designers.gp_ucb_pe import VizierGPUCBPEBandit
from vizier._src.benchmarks.experimenters import combo_experimenter

from vizier._src.benchmarks.experimenters.synthetic import bbob
from vizier_loop import designer_options
from yahpo import SCENARIOS, Yahpo

jax.config.update("jax_enable_x64", True)

TASKS = {
    "pest": combo_experimenter.PestControlExperimenter,
    "contamination": combo_experimenter.ContaminationExperimenter,
    "centroid": combo_experimenter.CentroidExperimenter,
    "ising": combo_experimenter.IsingExperimenter,
}


BBOB = {"sphere": bbob.Sphere, "bueche": bbob.BuecheRastrigin}


class Mixed:
    """Shifted 20D BBOB with ten grid levels per nominal variable (Appendix D.1)."""
    d = 20
    k = 10
    grid = np.linspace(-5., 5., k)

    def __init__(self, task, seed, categorical):
        self.categorical = categorical
        self.function = BBOB[task]
        self.shift = np.random.default_rng(seed).uniform(-5., 5., self.d)
        self.center = [0] * categorical + [0.] * (self.d - categorical)
        # Both selected functions are separable. Continuous coordinates attain
        # their minimum at the shift. Minimize each nominal coordinate exactly.
        optimum = self.shift.tolist()
        for i in range(categorical):
            def contribution(j):
                delta = np.zeros(self.d)
                delta[i] = self.grid[j] - self.shift[i]
                return self.function(delta)
            optimum[i] = min(range(self.k), key=contribution)
        self.minimum = self.loss(optimum)

    def loss(self, x):
        n = self.categorical
        if (len(x) != self.d or not all(isinstance(j, int) and 0 <= j < self.k for j in x[:n])
                or not all(-5. <= v <= 5. for v in x[n:])):
            raise ValueError(f"Invalid mixed point {x}")
        point = np.array(x, dtype=float)
        point[:n] = self.grid[x[:n]]
        return self.function(point - self.shift)


class Objective:
    def __init__(self, task, seed):
        self.simulator = TASKS[task](random_seed=seed)
        self.problem = self.simulator.problem_statement()
        self.params = self.problem.search_space.parameters
        self.d = self.categorical = len(self.params)
        self.minimum = None
        self.k = len(self.params[0].feasible_values)
        rng = np.random.default_rng(seed)
        self.labels = [rng.permutation(p.feasible_values).tolist() for p in self.params]
        self.center = [0] * self.d

    def loss(self, x):
        if len(x) != self.d or not all(0 <= j < self.k for j in x):
            raise ValueError(f"Invalid point {x}")
        t = vz.Trial(parameters={p.name: labels[j] for p, labels, j in zip(self.params, self.labels, x)})
        self.simulator.evaluate([t])
        return t.final_measurement.metrics[self.problem.single_objective_metric_name].value


def combo(process, objective, seed, trials, initial):
    def send(message):
        print(message, file=process.stdin, flush=True)

    send(f"{objective.d} {objective.k} {seed} {trials} {objective.categorical}")
    send(initial)
    for _ in range(trials - 1):
        response = process.stdout.readline()
        if not response:
            raise RuntimeError(f"Combo worker exited during seed {seed}")
        ns, scores, *values = response.split()
        ns, scores = int(ns), int(scores)
        x = [int(v) if i < objective.categorical else float(v) for i, v in enumerate(values)]
        value = objective.loss(x)
        send(value)
        yield x, value, ns / 1e6, scores
    if process.stdout.readline().strip() != "done":
        raise RuntimeError("Combo failed to finish the study")


def vizier(options, objective, seed, trials, initial):
    if isinstance(objective, (Mixed, Yahpo)):
        problem = vz.ProblemStatement()
        for i in range(objective.d):
            if i < objective.categorical:
                problem.search_space.root.add_categorical_param(f"x_{i}", [str(j) for j in range(objective.k)])
            else:
                problem.search_space.root.add_float_param(f"x_{i}", -5., 5.)
        problem.metric_information.append(vz.MetricInformation(name="loss", goal=vz.ObjectiveMetricGoal.MINIMIZE))
        params = problem.search_space.parameters
    else:
        problem, params = objective.problem, objective.params
    designer = VizierGPUCBPEBandit(problem, rng=jax.random.PRNGKey(seed), **options)

    def complete(i, x, value):
        t = vz.Trial(parameters={p.name: p.feasible_values[j] if i < objective.categorical else j
                                 for i, (p, j) in enumerate(zip(params, x))}, id=i)
        t.complete(vz.Measurement(metrics={problem.single_objective_metric_name: value}))
        designer.update(vza.CompletedTrials([t]), vza.ActiveTrials())

    complete(1, objective.center, initial)
    for i in range(2, trials + 1):
        start = time.perf_counter_ns()
        suggestion = designer.suggest(1)[0]
        jax.effects_barrier()
        elapsed = time.perf_counter_ns() - start
        values = [suggestion.parameters[p.name].value for p in params]
        x = [params[j].feasible_values.index(v) if j < objective.categorical else v
             for j, v in enumerate(values)]
        value = objective.loss(x)
        complete(i, x, value)
        yield x, value, elapsed / 1e6, None


def run(args, process, output):
    cache = {} if args.reuse_optimizer else None
    if not args.combo_only:
        options = designer_options(args.scores, args.pad, cache, args.task)
    hpo = Yahpo(args.task, args.instance, args.data) if args.task in SCENARIOS else None
    for index, seed in enumerate(args.seeds):
        obj = (Mixed(args.task, seed, args.categorical) if args.task in BBOB
               else hpo or Objective(args.task, seed))
        initial = obj.loss(obj.center)
        arms = {"combo": combo(process, obj, seed, args.trials, initial)}
        if not args.combo_only:
            arms["vizier"] = vizier(options, obj, seed, args.trials, initial)
        for name in (reversed(arms) if (index + args.vizier_first) % 2 else arms):
            seen = {tuple(obj.center)}
            best = initial
            for i, (x, value, ms, scores) in enumerate(arms[name], 2):
                best = min(best, value)
                row = dict(task=args.task, instance=args.instance, categorical=obj.categorical, minimum=obj.minimum,
                           seed=seed, arm=name, trial=i, initial=initial, x=x, value=value,
                           best=best, ms=ms, repeated=tuple(x) in seen, acquisition_evaluations=scores,
                           eagle_budget=None if args.combo_only else args.scores,
                           padding=args.pad, reuse_optimizer=args.reuse_optimizer)
                print(json.dumps(row, allow_nan=False), file=output, flush=True)
                seen.add(tuple(x))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=[*TASKS, *BBOB, *SCENARIOS])
    parser.add_argument("--instance", type=int)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "yahpo")
    parser.add_argument("--categorical", type=int, choices=[5, 10, 15])
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--scores", type=int, default=75000)
    parser.add_argument("--pad", action="store_true")
    parser.add_argument("--vizier-first", action="store_true")
    parser.add_argument("--combo-only", action="store_true", help="Run Combo without Vizier")
    parser.add_argument("--reuse-optimizer", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--java", default="java")
    parser.add_argument("--classpath", default="combo-bench/build/install/combo-bench/lib/*")
    args = parser.parse_args()
    if (args.task in BBOB) != (args.categorical is not None):
        parser.error("--categorical is required only for mixed BBOB")
    if (args.task in SCENARIOS) != (args.instance is not None):
        parser.error("--instance is required only for YAHPO tasks")
    if any(not 0 <= seed < 2**31 for seed in args.seeds):
        parser.error("Seeds must be non-negative JVM ints")
    if args.trials < 2 or args.scores <= 0 or args.scores % 25 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct seeds, at least two trials and a positive multiple of 25 scores")
    command = [args.java, "-Xmx1g", "-XX:-UsePerfData", "-Xlog:all=warning:stderr",
               "-XX:ActiveProcessorCount=1", "--enable-native-access=ALL-UNNAMED",
               "--add-modules=jdk.incubator.vector", "-cp", args.classpath, "com.eignex.combo.bench.CategoricalLoop"]
    with args.output.open("x") as output, subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
        try:
            run(args, process, output)
        finally:
            process.stdin.close()
        if process.wait():
            raise SystemExit("Combo worker failed")
