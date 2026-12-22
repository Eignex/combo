# Combo A/B benchmarks

Run `./gradlew :combo-bench:smoke` from the repository root to check GP and forest
locally. You need Bash and jq. Gradle supplies JDK 25.

## Compare on Eignex Lab

Use pushed refs and the [Lab CLI](https://github.com/Eignex/eignex-lab/blob/main/docs/runs.md).
[pair.sh](lab/pair.sh) prints a request. Only `lab run` submits it.

```bash
# Compare two revisions using GP.
mkdir -p combo-bench/build
combo-bench/lab/pair.sh quadratic,noisy main my-branch gp > combo-bench/build/pair.json
job=$(lab run combo-bench/build/pair.json | jq -er .id) &&
  lab wait "$job" && lab cases "$job" --paired

# Compare GP and forest on the same revision.
combo-bench/lab/pair.sh all main main gp forest > combo-bench/build/algorithms.json
lab run combo-bench/build/algorithms.json
```

Choose `all`, `smoke`, or a comma-separated list of `quadratic`, `multimodal`,
`logarithmic`, `noisy` and `conditional`. Omit the algorithms to run `gp,forest,random`
on both sides.

Each pair runs on one worker with the same seed and budget. Defaults are six seeds,
three passes and 32 evaluations per algorithm. **Lower `best-regret` is better.**

See [diagnostic studies](DIAGNOSTICS.md) for fitting, noise and calibration experiments.
