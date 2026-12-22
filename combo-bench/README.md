# Combo A/B benchmarks

Run `./gradlew :combo-bench:smoke` from the repository root to check both suites
locally. You need Bash and jq. Gradle supplies JDK 25.

See [classic BO search experiments](SEARCH.md) for frozen acquisitions, the Vizier reference and paired study campaigns.

## Compare on Eignex Lab

Use pushed refs and the [Lab CLI](https://github.com/Eignex/eignex-lab/blob/main/docs/runs.md).
[pair.sh](lab/pair.sh) prints a request. Only `lab run` submits it.

```bash
# Compare two revisions using GP.
mkdir -p combo-bench/build
combo-bench/lab/pair.sh quadratic,noisy main my-branch gp > combo-bench/build/pair.json
job=$(lab run combo-bench/build/pair.json | jq -er .id) &&
  lab wait "$job" && lab cases "$job" --paired

# Compare contextual policies on the same revision.
combo-bench/lab/pair.sh bandit main main linear online-forest > combo-bench/build/algorithms.json
lab run combo-bench/build/algorithms.json
```

| Suite | Workloads | Default algorithms | Lower is better |
| --- | --- | --- | --- |
| `all` | `quadratic`, `multimodal`, `logarithmic`, `noisy`, `conditional` | `gp,forest,random` | `best-regret` after 32 evaluations |
| `bandit` | `changing-load`, `delayed`, `drift`, `nonlinear` | `linear,online-forest,random` | `cumulative-regret` over 256 decisions |

Use a suite name, a comma-separated subset of one suite, or `smoke` for a short GP/forest run.
Each pair shares a worker, seed and budget. Defaults are six seeds and three passes.

Bandits see the same loads and noise. Regret sums the gap between the best feasible
mean reward at each load and the chosen action's mean reward. `delayed` waits eight
more decisions before feedback, `drift` reverses preferences halfway through, and
`nonlinear` rewards two extra workers above load.

See [diagnostics](DIAGNOSTICS.md) for BO studies and the
[forest default comparison](DIAGNOSTICS.md#contextual-forest-default).
