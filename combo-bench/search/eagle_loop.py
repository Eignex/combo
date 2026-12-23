"""Run independent Vizier Eagle BO trajectories from Combo pilot-ucb loop reports."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from eagle import strategy, ucb


@lru_cache(maxsize=8)
def optimizer(d, scores):
    eagle = strategy(d, scores)

    @jax.jit
    def run(key, x, alpha, inverse):
        def score(features, _):
            z = features.continuous.padded_array
            repeated = jnp.any(jnp.all(z[:, None, :] == x[None, :, :], axis=2), axis=1)
            return jnp.where(repeated, -jnp.inf, ucb(z, x, alpha, inverse))

        return eagle(score_fn=score, count=1, seed=key)

    return run


def loss(points, family):
    delta = points - np.linspace(0.17, 0.83, points.shape[-1])
    terms = delta ** 2
    if family == "rotated":
        terms += 5 * (delta - np.roll(delta, -1, axis=-1)) ** 2
    return terms.mean(axis=-1)


def trajectory(initial, family, steps, scores, seed):
    n, d = initial.shape
    run = optimizer(d, scores)
    # Pad the inactive rows outside the box to keep a single compiled shape per study.
    x = np.full((n + steps, d), -1.0)
    x[:n] = initial
    inverse = np.zeros((len(x), len(x)))
    alpha = np.zeros(len(x))
    kernel = np.zeros_like(inverse)
    rewards = np.empty(len(x))
    for i in range(len(x) - 1):
        distances = np.sum((x[:i + 1] - x[i]) ** 2, axis=1)
        kernel[i, :i + 1] = kernel[:i + 1, i] = np.exp(-0.5 * distances / (0.16 * d))
        kernel[i, i] += 1e-6 + 1e-10
        rewards[i] = -loss(x[i], family)
        m = i + 1
        if m < n:
            continue
        y = rewards[:m]
        centered = (y - y.mean()) / (y.std() or 1.0)
        lower = np.linalg.cholesky(kernel[:m, :m])
        inverse[:m, :m] = np.linalg.inv(lower)
        alpha[:m] = np.linalg.solve(lower.T, np.linalg.solve(lower, centered))
        key = jax.random.fold_in(jax.random.PRNGKey(seed), m - n)
        result = run(key, x, alpha, inverse)
        point = np.asarray(result.features.continuous).reshape(d)
        if not np.all((point >= 0) & (point <= 1)) or np.any(np.all(point == x[:m], axis=1)):
            raise ValueError("Invalid or repeated Eagle suggestion")
        x[m] = point
        yield point


def compare(report):
    with (report / "runtime.txt").open() as stream:
        p = dict(item.split("=", 1) for item in stream.readline().strip().strip("{}").split(", "))
    family = p["workloads"]
    if p["phase"] != "loop" or p["model"] != "pilot-ucb" or family not in ("smooth", "rotated"):
        raise ValueError("Expected a smooth or rotated pilot-ucb loop")
    d, steps, scores, seed = map(int, (p["dimensions"], p["budget"], p["scores"], p["seeds"]))
    initial = np.loadtxt(report / "initial.csv", delimiter=";", ndmin=2)
    if initial.shape != (int(p["history"]), d) or not np.all((initial >= 0) & (initial <= 1)):
        raise ValueError("Invalid initial design")
    with (report / "seeded.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != steps or any(int(r["scored"]) != (i + 1) * scores for i, r in enumerate(rows)):
        raise ValueError("Incomplete Klause score budget")
    points = np.array([[float(v) for v in r["coordinates"].split(";")] for r in rows])
    if points.shape != (steps, d) or not np.all((points >= 0) & (points <= 1)):
        raise ValueError("Invalid Klause trajectory")
    if len(np.unique(np.vstack((initial, points)), axis=0)) != len(initial) + steps:
        raise ValueError("Repeated point in Klause study")
    baseline = loss(initial, family).min()
    best = np.minimum.accumulate(np.minimum(baseline, loss(points, family)))
    np.testing.assert_allclose(best, [float(r["best"]) for r in rows], atol=1e-12, rtol=0)
    incumbent = baseline
    for step, point in enumerate(trajectory(initial, family, steps, scores, seed), 1):
        incumbent = min(incumbent, loss(point, family))
        yield family, d, seed, step, baseline, best[step - 1], incumbent, ";".join(map(str, point))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["family", "dimensions", "seed", "step", "initial", "klause", "eagle", "eagle_point"])
        for path in args.reports:
            writer.writerows(compare(path))
            output.flush()
            print(path, flush=True)
