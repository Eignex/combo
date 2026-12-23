"""Replay GP-UCB-PE's Eagle on the exact frozen Combo pilot and verify each arm."""
import argparse
import ast
import csv
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import vizier
from vizier import pyvizier as vz
from vizier._src.algorithms.optimizers import eagle_strategy as es, vectorized_base as vb
from vizier.pyvizier import converters

jax.config.update("jax_enable_x64", True)


def config():
    # Extract the tuned constants without importing Vizier's full GP stack.
    module = Path(vizier.__file__).parent / "_src/algorithms/designers/gp_ucb_pe.py"
    node = next(n for n in ast.walk(ast.parse(module.read_text())) if isinstance(n, ast.Assign)
                and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "default_eagle_config")
    kwargs = {}
    for arg in node.value.keywords:
        if arg.arg == "mutate_normalization_type":
            kwargs[arg.arg] = es.MutateNormalizationType[arg.value.attr]
        else:
            kwargs[arg.arg] = ast.literal_eval(arg.value)
    return es.EagleStrategyConfig(**kwargs)


def posterior(d, report=None):
    samples = Path(__file__).resolve().parents[1] / "src/main/resources/search-pilot.txt"
    if d <= 32:
        x = np.loadtxt(samples).flatten()[:32 * d].reshape(32, d)
    else:
        x = np.loadtxt(report / "initial.csv", delimiter=";")
        if x.shape != (32, d) or not np.all((0 <= x) & (x <= 1)):
            raise ValueError("Invalid wide pilot design")
    y = -np.mean((x - np.linspace(0.17, 0.83, d)) ** 2, axis=1)
    y = (y - y.mean()) / y.std()
    distance = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1)
    kernel = np.exp(-0.5 * distance / (0.16 * d))
    lower = np.linalg.cholesky(kernel + (1e-6 + 1e-10) * np.eye(len(x)))
    alpha = np.linalg.solve(lower.T, np.linalg.solve(lower, y))
    return tuple(map(jnp.asarray, (x, alpha, np.linalg.inv(lower))))


def ucb(z, x, alpha, inverse):
    distance = jnp.sum((z[:, None, :] - x[None, :, :]) ** 2, axis=-1)
    k = jnp.exp(-0.5 * distance / (0.16 * x.shape[1]))
    variance = jnp.maximum(0.0, 1.0 - jnp.sum((k @ inverse.T) ** 2, axis=-1))
    return k @ alpha + 1.8 * jnp.sqrt(variance)


def verify(report, d, params):
    probes = np.stack([np.zeros(d), np.ones(d), np.full(d, 0.42), params[0][0]])
    expected = ucb(probes, *params)
    files = sorted(report.glob("*-probes.txt"))
    if not files:
        raise ValueError("Supply the report directory of a frozen pilot case")
    for path in files:
        np.testing.assert_allclose(np.loadtxt(path), expected, atol=1e-7, rtol=0)
        with path.with_name(path.name.removesuffix("-probes.txt") + ".csv").open() as stream:
            for row in csv.DictReader(stream):
                pt = np.fromstring(row["coordinates"], sep=";").reshape(1, d)
                np.testing.assert_allclose(ucb(pt, *params), float(row["value"]), atol=1e-7, rtol=0)


def strategy(d, budget):
    problem = vz.ProblemStatement()
    for i in range(d):
        problem.search_space.root.add_float_param(f"x{i}", 0.0, 1.0)
    converter = converters.TrialToModelInputConverter.from_problem(problem, scale=True, max_discrete_indices=0)
    if budget <= 0 or budget % 25:
        raise ValueError("Eagle reference budgets must be positive multiples of 25")
    return vb.VectorizedOptimizerFactory(
        strategy_factory=es.VectorizedEagleStrategyFactory(eagle_config=config()),
        max_evaluations=budget, suggestion_batch_size=25)(converter)


def replay(args):
    d = args.dimensions
    params = posterior(d, args.report)
    verify(args.report, d, params)
    print("dimensions,seed,rows,ms,score")
    for budget in args.budgets:
        optimizer = strategy(d, budget)

        @jax.jit
        def run(key, x, alpha, inverse):
            return optimizer(score_fn=lambda z, _: ucb(z.continuous.padded_array, x, alpha, inverse),
                             count=1, seed=key)

        for i in range(-2, args.seeds):
            seed = jax.random.PRNGKey(i % 2**32).block_until_ready()
            start = time.perf_counter()
            result = jax.block_until_ready(run(seed, *params))
            elapsed = (time.perf_counter() - start) * 1000
            point = np.asarray(result.features.continuous).reshape(1, d)
            if not np.all((point >= 0.0) & (point <= 1.0)):
                raise ValueError("Out-of-box Eagle result")
            score = float(ucb(point, *params)[0])
            np.testing.assert_allclose(score, float(result.rewards[0]), atol=1e-7, rtol=0)
            print(f"{d},{i},{budget},{elapsed},{score}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("dimensions", type=int, choices=(2, 8, 16, 32, 64, 128, 256))
    parser.add_argument("--budgets", nargs="+", type=int, default=[450, 75000])
    parser.add_argument("--seeds", type=int, default=7)
    replay(parser.parse_args())
