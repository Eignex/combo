# Classic BO search experiments

See the [measured results and rollout decision](SEARCH_RESULTS.md).

Use the Bench SDK adapter with `study=search`. The requests in [lab/campaigns](lab/campaigns)
run all strategies for a row in one worker attempt, with order rotated across seeds and repeats.
Use the maintained lab client and replace the base ref with the full pushed commit.
Keep automatic placement and retain failed attempts. Only complete accepted rows enter analysis.

## Decision rule

Freeze the screening and confirmation seed sets separately. Start with ten independent
eight-dimensional histories in each family, eight common initial points, then 25 GP/EI
evaluations. Normalize each post-suggestion best latent loss by the initial minimum
with a floor of 1e-9. All synthetic minima are zero. Area is the arithmetic mean of
these normalized gaps. Lower is better.

Select one candidate across families by the smallest mean paired area difference,
weighting families equally. A family qualifies for confirmation when that candidate's
mean paired difference from general is at most 0.02 and median paired p95 latency
ratio is at most 1.10. Freeze the candidate and qualifying families before running
30 disjoint confirmation seeds with 100 evaluations. Report paired 95% bootstrap
intervals across seeds, averaging repetitions within seed. Require the upper area
difference bound below 0.02, no regression in feasibility or exclusions, and review
final regret and p95 latency. Require at least 20x speedup and 90% fewer allocated
bytes at comparable work on the 8–32 dimensional box probes. An objective family
is not visible to the router. A partial pass cannot justify switching all boxes.

The subsequent switch to a shared Klause engine was an architectural decision.
Its [results](SEARCH_RESULTS.md#default-klause-acquisition-search) report each
miss against the original thresholds.

## Run a paired campaign

From the repository root, set `LAB` to the maintained lab client and `REF` to
a pushed full commit. Keep each request beside its case snapshot. The following
example submits paid work. Inspect the screen summary before submitting confirmation.

```bash
mkdir -p build/search
jq --arg ref "$REF" '.base.ref=$ref' combo-bench/lab/campaigns/search-screen.json > build/search/screen.json
job=$("$LAB" run build/search/screen.json | jq -er .id)
"$LAB" wait "$job"
"$LAB" cases "$job" --json > build/search/screen.jsonl
python3 combo-bench/search/analyze.py build/search/screen.json build/search/screen.jsonl \
    --confirmation build/search/confirm.json
```

The analyzer rejects incomplete pairs and duplicate rows. It writes the proposed
held-out request only when at least one family qualifies. It keeps the tested
commit and uses fresh histories. Run the generated request by substituting
`confirm` for `screen` in the last four commands and omitting `--confirmation`.
The reported `confirmed` list covers area and latency screening only. Check
actual points, feasibility, allocations, final regret and speed separately.
The pilot and scale templates use the same commands without `--confirmation`.
Their score deltas are candidate minus general, so higher is better. Each pilot
dimension reuses a single posterior. Consecutive timing samples use consecutive
search seeds and can overlap across pilot rows.

## Seeded four-axis study

For the preselected Klause recipe use `search-seeded-screen.json` in the
commands above. Keep all three arms together in both stages. The analyzer
uses seeded versus general for the same qualification and confirmation
thresholds. It reports seeded versus dense multistart separately under
`vs_multistart`. Screening uses seeds 7101–7110 and the generated subset of
`search-seeded-confirm.json` uses 8101–8130. Both stages start with eight
common observations in eight dimensions and use GP expected improvement.

The `seeded` arm uses the production `KlauseAcquisitionOptimizer` with four
starts, up to 64 fresh draws, checked historical guides and a limit of 448
distinct scores. Only validated seeds and Klause incumbents can win. The
`general`, `multistart`, `population` and `uniform` arms are historical controls
compiled from `combo-bench/src/reference` into a separate benchmark jar.
Replaying the earlier single-start experiment requires its recorded revision.

## GP refitting probes

To replay the [factor reuse comparison](SEARCH_RESULTS.md#extending-cholesky-factors-during-gp-tuning),
use the local adapter below with these request parameters and run every planned case.

```json
{
  "study": "search", "phase": "loop", "model": "gp-ei", "arms": "seeded",
  "workloads": "smooth,rotated", "dimensions": "8,32,64", "seeds": "9301,9302,9303",
  "history": "8", "budget": "200", "scores": "448"
}
```

On JVMs with calling-thread CPU timing enabled, `fit-cpu-ms` measures time
inside the surrogate fitter and `total-cpu-ms` measures the timed calls to
suggest. Leave `recommend` disabled when comparing the two, since a final
recommendation can trigger another fit outside those calls. Compare all
columns of `seeded.csv` except `cumulative_ms`, and all columns of
`seeded-batches.csv` except `ms`, before interpreting timing changes.

## Local probes

Use JDK 25, jq and the repository's standard Gradle environment. Through 32 dimensions the pilot
uses the first `32 * dimensions` entries of the shared row-major fixture
generated with `numpy.random.default_rng(42).random(1024)`. Above 32 dimensions
the JVM draws the design from Kotlin `Random(42)` independently of the search seed.
Eagle reads the wide design from the report's `initial.csv`. The pilot fits a zero-mean
RBF GP to standardized negative mean squared distances from a linear ramp
between 0.17 and 0.83. The length scale is `0.4 * sqrt(d)`. Both implementations
maximize the posterior mean plus 1.8 latent standard deviations.

```bash
./gradlew :combo-bench:installDist
cli=combo-bench/build/install/combo-bench/bin/combo-bench
out=$(mktemp -d)
jq '.bench.request | .parameters.dimensions="8" | .parameters.seeds="0"' \
    combo-bench/lab/campaigns/search-pilot.json > "$out/request.json"
"$cli" plan "$out/request.json" | jq -e '.cases[0]' > "$out/case.json"
"$cli" run "$out/case.json" "$out/run"
jq '.metrics' "$out/run/result.json"
```

To compare Google Vizier Eagle, use an isolated Python 3.11 CPU environment.
The optional reference reads the installed GP-UCB-PE constants and uses the
actual vectorized strategy. It verifies four probe scores and independently
rescores each reported winner to absolute tolerance 1e-7. Timing synchronizes
the JAX result. Seed -2 includes compilation and -1 warms up the compiled path.
Exclude both from warm summaries. Use the same CPU allocation in each runtime
and keep these local timings separate from lab timings.

```bash
python3.11 -m venv "$out/venv"
"$out/venv/bin/pip" install -r combo-bench/search/requirements.txt
"$out/venv/bin/python" combo-bench/search/eagle.py "$out/run/report" 8 --budgets 450 2000 10000
```

### Compare longer BO trajectories with Eagle

Run a single-point `pilot-ucb` loop on a smooth or rotated quadratic. Both
arms start with the same observations and refit the pilot RBF posterior on
their own growing histories, with fixed hyperparameters and standardized
responses. Klause spends part of its score budget on excluded history guides.
Eagle uses its standard vectorized strategy without population warm starts.
Both exclude previously observed points. Use a multiple of 25 scores for Eagle.
The script checks the actual Klause count at every step and independently
recomputes its incumbent. Its output records the initial best loss, both best
losses after each step and Eagle's coordinates. Lower loss is better.

```bash
jq -n '{parameters: {study:"search", phase:"loop", workloads:"rotated",
  dimensions:"64", history:"8", arms:"seeded", model:"pilot-ucb",
  scores:"450", budget:"200", seeds:"9401"}}' > "$out/loop.json"
"$cli" plan "$out/loop.json" | jq -e '.cases[0]' > "$out/loop-case.json"
"$cli" run "$out/loop-case.json" "$out/loop"
"$out/venv/bin/python" combo-bench/search/eagle_loop.py "$out/loop/report" --output "$out/regret.csv"
```

Pass multiple report directories together to reuse JAX compilations. The
reference pads inactive GP rows with zero weights to keep a fixed shape and
uses a dense inverse of the Cholesky factor. Use it for regret comparisons
only. For latency use the frozen pilot with warmup in both runtimes.

### Compare the full Vizier GP-UCB-PE designer

Use a `gp-ei` loop with the `seeded` arm, a batch size of one and a smooth
or rotated objective. The example uses the Python environment from the
[local probes](#local-probes) and adds the dependencies for GP fitting.

```bash
"$out/venv/bin/python" -m pip install jaxopt==0.8.5 typeguard==2.13.3
jq -n '{parameters: {study:"search", phase:"loop", workloads:"smooth",
  dimensions:"8", history:"8", arms:"seeded", model:"gp-ei",
  scores:"448", budget:"25", seeds:"9301"}}' > "$out/gp.json"
"$cli" plan "$out/gp.json" | jq -e '.cases[0]' > "$out/gp-case.json"
"$cli" run "$out/gp-case.json" "$out/gp"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=True OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$out/venv/bin/python" combo-bench/search/vizier_loop.py "$out/gp/report" --output "$out/stock.jsonl"
"$out/venv/bin/python" combo-bench/search/vizier_loop.py "$out/gp/report" --pad --reuse-optimizer \
  --scores 450 --output "$out/short-search.jsonl"
```

By default the reference uses the stock designer and Eagle's 75,000-score
budget. The optional `--pad` uses Vizier's power-of-two trial padding, which
can change suggestions. With `--reuse-optimizer`, reports of the same
dimension share the stateless Eagle optimizer object to reduce JAX
recompilation. Each study has its own designer, GP and random stream.
An Eagle invocation still creates a fresh population. The score budget
controls the population search. Vizier also scores prior points, so 450
and 448 are only approximately matched.

For timing, give both processes the same CPU allocation. Run a fresh
process per dimension and budget, passing the reports together in the
same order that Combo ran the cases. Keep cold and subsequent studies
separate. Times include fitting, acquisition search and compilation within
`suggest`. They exclude process startup, objective evaluation and the update
that records each observation. The JSON lines contain both incumbents,
both suggestion times, Vizier's proposed coordinates and a repeat flag.
Divide incumbent loss by the initial minimum to compare normalized simple
regret. Both test objectives have optimum zero.

### Compare categorical simulators from the Vizier paper

[Figure 9 and Appendix D.2](https://arxiv.org/html/2408.11527v1#S4.SS3)
use problems from Oh et al.'s COMBO benchmark suite. The Python runner
uses the simulators in google-vizier directly. No dataset is required.

| Task | Vizier 0.1.24 search space |
| --- | --- |
| `pest` | 25 stages, each with five choices |
| `contamination` | 25 Boolean interventions |
| `centroid` | 24 edges, each with three choices |
| `ising` | 24 Boolean edges on a 4×4 grid. The figure caption says 20. |

Use the same installed distribution, Python dependencies and CPU settings
as the full GP comparison. Put JDK 25 on PATH. The JVM inherits Python's
CPU affinity. Each process runs one task and alternates arm order by seed.

```bash
for task in pest contamination; do
  "$out/venv/bin/python" combo-bench/search/categorical.py "$task" \
    --trials 25 --seeds 9301 9302 9303 --pad --reuse-optimizer \
    --scores 450 --output "$out/$task.jsonl"
done
```

The paper normally uses 100 total trials and 20 repeats. For that scale
use `--trials 100 --seeds {9301..9320}` in Bash. Omit `--scores` to use
Eagle's 75,000-score budget. Padding and optimizer reuse are optional.
Use separate output paths for each run.

Each seed fixes the simulator and independently shuffles every coordinate's
labels. Both designers see the original labels and start at Vizier's
categorical center (index zero in every dimension). The same hidden mapping
is applied to both arms only for evaluation. Each subsequent JSON line
records one proposal, including repeats. Compare best observed cost at a
fixed trial count and the average best-so-far cost over trials. Lower is
better. No known optimum is assumed. The common center counts as trial one
and its cost is recorded as `initial`. Suggestion time excludes the simulator,
communication with the worker and recording the observation.

Combo encodes Booleans directly and nominal variables with indicators.
Its Klause optimizer uses bounded backtracking for purely discrete problems.
The four-axis local search is used for real and mixed problems. The reported
`acquisition_evaluations` are actual Combo scores, which can fall below the
448 cap. Vizier's `eagle_budget` is a configured limit, not a measured count.

### Compare mixed BBOB spaces in the lab

The [Vizier GP Bandit paper](https://arxiv.org/html/2408.11527v1#A4.SS1)
shifts each coordinate independently and maps categorical parameters to
10 equally spaced levels on [−5, 5]. We use Vizier's 20D Sphere and
Büche–Rastrigin implementations, with the first 5, 10 or 15 parameters
categorical. The same seed gives the same shift across tasks and mixes.
The common center has categorical index zero (−5) and continuous value
zero. Both optimizers minimize cost. Combo fits the negative cost.
Mixed studies use `SearchTransform` with `GaussianProcessSurrogate()` and the
default Klause search. Grouped fitting and mixed moves apply automatically
with 24 tuning trials, EI and 448 acquisition scores. For the original comparison
using independent feature scales, check out the measured revision linked in
[the results](SEARCH_RESULTS.md#mixed-bbob-comparison-with-vizier).

Both functions are separable. The continuous optimum equals the shift.
To obtain the mixed optimum, the driver evaluates all ten levels of each
categorical coordinate with the remaining coordinates at their continuous
optima. It combines the minimizing levels and evaluates that feasible
point. This calculation is used only for analysis. Each incumbent gap
is divided by the gap at the shared center. The trajectory average
includes the center as trial one. Each repeat consumes a trial.

The lab manifest builds the Linux x86-64 interpreter and pinned wheels
once, then ships the archive as a declared input. Each row runs both
designers sequentially, Vizier first on even seeds. Timings cover all
suggestions after the center, including GP fits, acquisition search and
cold compilation. Runtime extraction, process startup, updating history
and objective evaluation are excluded. Use default Eagle (75,000 scores)
with power-of-two trial padding and optimizer reuse within a study.
Each study gets a fresh JVM and Python process.

To reproduce the two paid campaigns with the maintained lab client,
set `LAB` and `REF` as above and run from the repository root.

```bash
mkdir -p build/mixed
jq --arg ref "$REF" '.base.ref=$ref' combo-bench/lab/campaigns/search-mixed.json > build/mixed/long.json
jq '.name="combo-mixed-bbob-shares" | .bench.request.parameters += {categorical:"5,15",trials:"25"}' \
   build/mixed/long.json > build/mixed/shares.json
for variant in long shares; do
  request="build/mixed/$variant.json"
  id=$("$LAB" run "$request" | jq -er .id)
  "$LAB" wait "$id"
  "$LAB" cases "$id" --json > "build/mixed/$variant.jsonl"
  python3 combo-bench/search/mixed_results.py "$request" "build/mixed/$variant.jsonl"
done
```

The analyzer checks the complete planned set, reports mean normalized
regret and trajectory average, and computes the median of paired time
ratios. Compare all three category shares at trial 25. The 50% cases
also report trial 100. To check the raw trajectories and reproduce the
error breakdown, fetch the completed job using the command below. Use
the Python environment from the full Vizier comparison.

```bash
"$LAB" fetch "$id" "build/mixed/job-$id"
"$out/venv/bin/python" combo-bench/search/mixed_results.py "$request" \
  "build/mixed/job-$id/lab-cases.jsonl" --archive "build/mixed/job-$id"
```

### Compare mixed BO recipes

To reproduce the historical comparison, submit the measured revision below.
The current runner supports only the combined implementation. The historical
build shares a packaged Python runtime and objectives across both arms.
Each recipe runs in a fresh JVM on the
same worker within the paired attempt. The baseline uses the original
GP and Klause search. The candidate uses grouped GP fitting and mixed
Klause moves. Both use a shared center and 99 suggestions.

```bash
REF=5b296ac53a1e007c487d17f29e38ce7a81e74a70
mkdir -p build/regret
jq --arg ref "$REF" '
  .base.ref=$ref | .name="combo-mixed-regret-screen" |
  .description="Paired mixed GP/EI comparison at 448 scores" |
  .configs=[{label:"baseline","param.recipe":"baseline"},
            {label:"candidate","param.recipe":"mixed"}] |
  .bench.request.parameters += {categorical:"5,10,15",seed:"9501,9502,9503,9504"}' \
  combo-bench/lab/campaigns/search-mixed.json > build/regret/screen.json
jq '.name="combo-mixed-regret-confirm" |
    .bench.request.parameters += {categorical:"10",seed:([range(9601;9611)]|join(","))}' \
    build/regret/screen.json > build/regret/confirm.json
```

Submit the screen first. Confirm the 50% mix on disjoint shifts if mean
final regret improves for both functions there, neither mean area increases
by more than 0.02 and median paired suggestion time stays within 1.3 times
baseline for each function. Reject any invalid or repeated suggestion.
Keep the other two mixes as checks on generalization. For each campaign
set `variant` to `screen` or `confirm` and use the Vizier environment above.

```bash
request="build/regret/$variant.json"
id=$("$LAB" run "$request" | jq -er .id)
"$LAB" wait "$id"
archive="build/regret/job-$id"
"$LAB" fetch "$id" "$archive"
"$out/venv/bin/python" combo-bench/search/mixed_results.py "$request" \
  "$archive/lab-cases.jsonl" --archive "$archive"
```

The analyzer joins each workload and seed by case id, requires a common
worker for both arms and checks archived suggestions. Wins favor the
candidate. Deltas are candidate minus baseline. Intervals use the 2.5th
and 97.5th percentiles of 5,000 bootstrap resamples of the paired differences
within each task and mix. With four screening shifts these are descriptive.

### Refinement and real-world HPO

The [YAHPO campaign](lab/campaigns/search-yahpo.json) uses the
[YAHPO Gym 1.0.2 models](https://github.com/slds-lmu/yahpo_data/tree/e1a472a061fec6df2e090b3c72fe560d858c2062)
from the rbv2 collection (Binder, Pfisterer and Bischl, 2020, *Collecting
Empirical Data About Hyperparameters for Data Driven AutoML*). These are
surrogate predictions on OpenML classification tasks. No learners are
trained during a study. Minimize one minus predicted validation accuracy
at full training fraction and replicate 1. Report the best error and its
average through the requested horizon, including the shared center. The
global minimum is unknown. A trial improves on the center when its error
decreases. Use the same error metric for both designers.

Each study varies the three imputation choices and a fixed set of active
parameters. All other parameters are fixed or inactive. Map real coordinates
from [−5, 5] to the published bounds using the ConfigSpace log flags.
Both designers start at category index zero and the numeric midpoint in
the transformed space.

| Scenario | Other choices | Real parameters | Fixed settings |
| --- | --- | --- | --- |
| Ranger | Unordered factor handling | Sample fraction, mtry power | Gini, 500 trees, minimum node size 5 |
| SVM | Linear, polynomial, radial | Cost, tolerance | Polynomial degree 3, radial gamma 1 |
| XGBoost | None | Learning rate, gamma, L2, L1, subsample, minimum child weight, both column sampling fractions | Tree booster, 200 rounds, depth 6 |

The [driver](search/yahpo.py) evaluates the published ONNX graphs directly.
The preparation task checks model and metadata hashes before use. To run
a local smoke case after preparing the reference, use the commands below.

```bash
./gradlew :combo-bench:prepareRefinement
out=$(mktemp -d)
tar -xzf combo-bench/build/vizier/runtime.tar.gz -C "$out"
PYTHONPATH="$out/packages" "$out/runtime/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11" \
  -B "$out/categorical.py" svm --instance 3 --data combo-bench/build/yahpo \
  --seeds 9701 --trials 5 --combo-only --output "$out/trajectory.jsonl"
```

To cross-check the adapter, install the upstream Gym in a separate Python
3.11 environment. This keeps its ConfigSpace and NumPy versions isolated
from Vizier. The check compares all three scenarios on eight tasks with
endpoints and interior points.

```bash
uv run --python 3.11 --no-project --with yahpo-gym==1.0.2 --with ConfigSpace==0.6.1 \
  --with numpy==1.26.4 --with onnxruntime==1.22.1 combo-bench/search/check_yahpo.py
```

With a fetched lab archive and the extracted reference above, the analyzer
replays every suggestion. The optional aggregate pools complete pairs.
It omits pooled confidence intervals because several seeds share a dataset.
Uniform search starts at the same center, with 64 independent draws of
the remaining trial sequence per task using seeds 10000–10063. Draws use
the same transformed coordinates and equal probabilities for labels.
For paired Combo and Vizier traces, `category_delta` and `real_delta`
sum to the final Combo error minus the final Vizier error. The analyzer
swaps categorical and real settings between the two best points and
averages each group's contribution over the two swap orders. These
extra evaluations are diagnostics and cannot change the incumbents.

```bash
python="$out/runtime/cpython-3.11.17-linux-x86_64-gnu/bin/python3.11"
PYTHONPATH="$out/packages" "$python" -B combo-bench/search/mixed_results.py \
  "$request" "$archive/lab-cases.jsonl" --archive "$archive" --aggregate
PYTHONPATH="$out/packages" "$python" -B combo-bench/search/yahpo_random.py "$request"
```

For a paired revision comparison, set `designer` to `combo` and supply
`baseline` and `candidate` refs in the lab configs. Each arm uses the
same verified simulator inputs and one JVM per case. Leave `designer`
unset to pair the production Combo build with Vizier in each case.

Screen the continuous move change on Sphere and Büche–Rastrigin at 50%
categorical, 100 trials, seeds 9701–9704, and on all three rbv2 slices
at 50 trials, tasks 3, 31, 37 and 44, seeds 9701–9702. Advance only if
the mean normalized final gap across both synthetic tasks improves,
neither function's mean gap or area rises by more than 0.02, and the
mean final HPO error rises by at most 0.002 with median paired time
at most 1.15× baseline in each campaign. Apply the same criteria on
fresh shifts 9801–9810 and OpenML tasks 1067, 1489, 1590 and 40981 with
seeds 9801–9803. Compare task means alongside aggregate results.
For the second screen, use fresh synthetic shifts 9705–9708 and rbv2
seeds 9703–9704 with unchanged thresholds and confirmation sets.

### Search parameters

| Request parameter | Meaning |
| --- | --- |
| `phase` | `cheap` scores the analytic objective, `frozen` reuses a fitted model, `loop` calls the public study API. |
| `model` | `gp-ucb`, `gp-ei` or `forest-ei`. The frozen pilot requires GP UCB and 32 observations. Use `pilot-ucb` for the fixed-parameter loop above. |
| `history`, `dimensions` | One history size from 2 to 512 and a comma-separated dimension list from 2 to 256. |
| `anchors` | In a probe, score history points as guides and exclude them from selection. |
| `warmup`, `samples` | Discarded and measured maximizations with a reused optimizer. Loop rows run one study. |
| `scores` | Maximum seeded or dense scores per search, including guides. Check actual evaluations for an exact count comparison. The general reference uses its historical schedule of up to 448 fresh attempts plus history. |
| `width`, `population` | Maximum dense scoring batch and population size. Both are independent of external trial count. |
| `deadline-ms` | Optional soft deadline, e.g. 10, 100 or 1000, on unanchored unit-box probes. Stop after the first scoring batch crossing the deadline or at the count limit. Include that full batch and validation, report overruns and first scored batch latency. |
| `budget`, `batch` | External loop evaluations and sequential suggestion batch size, including a partial final batch. |
| `recommend` | With `true`, measure a separate 448-score posterior mean recommendation on every arm and evaluate its latent loss. |

Each report includes the runtime inventory, scores, coordinates and batch
traces. Time in each batch trace starts at the beginning of its call. Row
counts are cumulative across measured calls. A guide can win a batch and
remain excluded from the final selection. JVM allocation is measured on the
calling thread where supported. GC counters cover the whole process. Loop
latency includes suggestion and reservation, with completion and the synthetic
objective outside the timer. Single-call and small-sample p95s are descriptive.

Run `python3 combo-bench/search/sweep.py counts "$out/counts"` to reproduce
the equal-work comparison. Add `--eagle` in the reference environment to
verify and compare each case. Other local suites are `deadlines`, `history`,
`strategies` and `study`. Give each invocation a new directory. These are
diagnostics on single histories. They do not qualify a default.

Run `python3 combo-bench/search/audit.py build/search/screen.jsonl build/search/screen-out`
after `"$LAB" fetch "$job" build/search/screen-out` for a loop campaign.
This checks step counts, unit bounds, latent losses, incumbent consistency, final
regret and work counts. It reports repeats of decoded coordinates within each
arm. An exact rational assignment can share a binary64 projection with another
one. New loop traces include `initial.csv`, allowing the audit to check
exclusions against the initial history and recompute normalized regret area.
Older traces cover only the suggested sequence. Target-time ratios use only pairs where both arms reached the target.
Read them together with the hit-rate difference.

## Replay Klause's four-axis search on real boxes

Use a local Klause checkout with scored real moves (tested at `e031298f56`).
The replay task is registered for local Klause builds. From the
Combo root, set `KLAUSE` to the checkout's absolute path and run

```bash
mkdir -p build/search
./gradlew -q -Pklause.local="$KLAUSE" :combo-bench:replayKlauseBox > build/search/ordinary.csv
```

The optional `-Pklause.packed` flag requires the experimental
`RealBatchObjective` patch in that checkout. It adds a paired control and
routes the short neighborhoods through the matrix callback. The ordinary
run needs only Klause's existing `BatchObjective` and `MoveSource` APIs.
Neither build changes production optimizer selection.

| Arm | Search |
| --- | --- |
| cbls | Klause's standard `Cbls()` with sample batches. |
| packed | Same strategy with borrowed real matrices. The replay checks that scores, points and work counts match cbls. |
| compact | Replace only the move sources with 12 coordinate perturbations and four interpolations per pick. Keep scoring, feasible descent and scheduling. |
| seeded | Start compact at the best of 64 random proposals, charging all proposals to the budget. |
| four | Split the remaining budget across four sequential compact walks from the top distinct proposals. |
| multistart | Combo's dense box optimizer, scoring proposals from four walks together. |
| general | Combo's general local and random search with a fresh hybrid descent session. |

Each arm sees the same smooth quadratic or frozen 32-observation GP-UCB
per dimension. The replay rotates the arm order and discards four warmups
before measuring seven seeds. Pass `--args=1` for one measured seed.
Timers include search and scoring and exclude fitting, solver construction,
exact sample validation and the independent scalar rescore. Use a JDK with
thread CPU and allocation counters.

Compare `returned` (higher is better) and actual `rows`. Klause requests
cancellation after 448 scored rows, including repeated points and scalar
confirmations. It can finish an in-flight batch without committing a move.
`best_prefix` tracks the best score among the first 448 rows, including
uncommitted proposals. Dense search scores 448 distinct points. General
search uses its production attempt schedule. This is a local diagnostic
on unit boxes without exclusions. Only the paired study campaigns above
can establish an effect on regret.

## Isolate acquisition scoring

Run `"$cli" score-batches > "$out/scores.csv"` after installing the distribution.
This local JVM probe replays the same 768 eight-dimensional queries through
GP and forest expected improvement at 32 and 128 observations. Each pass
shuffles the order of eight batch widths from 1 to 64. Discard negative
rounds and summarize the remaining seven rounds separately per width and
history. Calling-thread CPU nanoseconds and allocated bytes per row include
matrix packing and score extraction. They exclude fitting and candidate
generation. The probe checks every score against a single full-batch call
to absolute tolerance 1e-8. Use the same JDK and CPU placement for each
revision. The JVM must expose thread CPU and allocation counters.

## Isolate GP covariance construction

Run `./gradlew -q :combo:benchmarkCovariance > "$out/covariance.csv"` for each
fresh JVM. The task runs in Combo's JVM test source set so it can exercise the
production kernel without exposing benchmark methods in the library API.
It uses the same feature rows, coordinate scales and kernel function for both
methods. Zero queries denotes symmetric training covariance. A batch of 32
queries measures rectangular cross-covariance.

The Gram variant subtracts a shared origin, scales the rows, accumulates
squared norms and calls Koblas SYRK or GEMM. This probe forces both methods
at every size. In a study, `GaussianProcessConfig(useGramCovariance = true)`
uses the Gram method only when both inputs have at least 32 points and there
are at least 64 features. Near cancellation and nonfinite intermediate results trigger a
direct coordinate calculation. Setup checks the maximum absolute difference
against the direct implementation, including a near-duplicate pair, at 1e-12.
Timing includes all per-call allocation, scaling and kernel evaluation.
After six warmup pairs, ten measured pairs alternate execution order. Compare
median calling-thread CPU nanoseconds and allocated bytes per matrix by shape
and family. These measurements exclude Cholesky, prediction and search.
