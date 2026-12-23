# Classic BO search results

## Real-world HPO and continuous refinement

At 25 evaluations, Vizier took **37.6 times as long as Combo** to
generate suggestions (median across pairs). Mean classification error
was **10.99% for Combo and 10.79% for Vizier**. Vizier achieved lower
error in 18 of 24 pairs. Both beat the mean error of uniform search in
each model family.

### YAHPO Gym comparison at 25 trials

[Lab job 20662's Combo build](https://github.com/Eignex/combo/commit/c9ebc0e6d102ff8b88276f764487c0beaf6d147e)
used the merged mixed GP and Klause search from PR #98. Vizier used
GP-UCB-PE 0.1.24 with trial padding and 75,000 Eagle scores. Both
designers started at the same center, with 24 subsequent suggestions.
Each pair shared a worker attempt. Even seeds ran Vizier first.
Times are median total suggestion seconds including cold compilation
and refits, excluding startup, simulator evaluation and observations.

| Family | Center error | Random error | Combo error | Vizier error | Combo wins | Combo s | Vizier s | Paired speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ranger | 12.234% | 10.288% | 9.702% | 9.662% | 2/8 | 3.57 | 130.21 | 36.1× |
| SVM | 16.652% | 12.705% | 12.473% | 12.162% | 0/8 | 3.54 | 130.77 | 36.5× |
| XGBoost | 13.637% | 12.283% | 10.790% | 10.533% | 4/8 | 3.78 | 180.59 | 47.7× |
| All | 14.175% | 11.759% | 10.988% | 10.786% | 6/24 | 3.61 | 136.56 | 37.6× |

The [protocol](SEARCH.md#refinement-and-real-world-hpo) uses fixed
slices of the rbv2 models on OpenML tasks 1067, 1489, 1590 and 40981.
These are surrogate predictions. They do not measure actual training
time or generalization to new datasets. The four tasks recur across
families and seeds 9851–9852. Treat the results as exploratory.
The comparison uses mean best error because the optimum is unknown.
Averaging incumbent error over all 25 trials gave 12.03% for Combo,
11.54% for Vizier and 12.29% for uniform search. The uniform reference
averages 64 independent sequences per task and family at the same budget.

### Where the error difference came from

For each pair we evaluated both combinations of one designer's final
categorical choices with the other's numeric settings. We averaged the
change from swapping each group first and last. The two columns add to
the final error difference, with positive values favoring Vizier. Each
task averages three model families and two seeds. Units are percentage
points, rounded independently.

| OpenML task | Categorical | Numeric | Combo minus Vizier |
| --- | ---: | ---: | ---: |
| 1067 | −0.012 | +0.151 | +0.140 |
| 1489 | +0.059 | +0.818 | +0.877 |
| 1590 | −0.039 | −0.379 | −0.418 |
| 40981 | +0.008 | +0.204 | +0.213 |
| All | +0.004 | +0.199 | +0.203 |

The largest difference was on task 1489. Combo trailed by 1.15 points
on SVM and 1.48 on XGBoost there. On task 1590 it led by 1.27 points
on XGBoost. The swaps describe the final configurations. They cannot
tell us whether model fitting, acquisition choice or the optimizer
caused the difference.

### Two-sided moves

The [candidate](https://github.com/Eignex/combo/commit/7d524519690a705f154f2ea03e48eac67d518a2b)
replaced random one-coordinate perturbations with paired positive and
negative steps on two coordinates per default scan. It retained label
switches, interpolation and periodic endpoint moves. In a pilot on
shift 9401 the trial-75 Sphere gap fell from 0.0869 to 0.0274 and the
Büche–Rastrigin gap fell from 0.0486 to 0.0439.

The [baseline](https://github.com/Eignex/combo/commit/f9668f0ad6ddbb147050470f006e8f7f35af8934)
won the subsequent synthetic screen. Job 20664 evaluated seeds 9701–9704
at 100 trials with ten categorical variables and ten real variables.
We divide each gap by the initial objective gap. Setting the final
incumbent’s real coordinates to their optimal values isolates the
categorical contribution. The rest is the real contribution.

| Function | Baseline gap | Candidate gap | Baseline real part | Candidate real part | Candidate wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sphere | 0.0515 | 0.0963 | 0.0174 | 0.0659 | 2/4 |
| Büche–Rastrigin | 0.0524 | 0.0733 | 0.0324 | 0.0516 | 1/4 |

Mean area increased from 0.1960 to 0.2680. Median paired suggestion time
was 0.987× baseline. The regression came primarily from the real
coordinates, even though the candidate revisited previous label
assignments more often (103 versus 72 in trials 26–100).

Job 20663 tested the same change on separate OpenML tasks 3, 31, 37
and 44 at 50 trials with seeds 9701–9702. Mean final error barely moved
(10.612% to 10.611%). The candidate won 8 of 24 pairs and tied two.
Mean error across the trajectory rose from 11.067% to 11.152%, and
median paired time rose 2.4%. The synthetic results failed the
[screening criteria](SEARCH.md#refinement-and-real-world-hpo), so we
kept the original move source and skipped confirmation.

### Signed interpolation

We froze expected improvement (EI) on 80 histories from the baseline
screen. These included 25, 50, 75 and 99 observations on each synthetic
run, and 25 and 49 on each HPO run. Each variant changed only the first
peer interpolation per scan, with the same search seed and 448 scores.
In unit coordinates the usual proposal is `x + w * (peer - x)` for a
uniform weight in [0, 1). The comparison measured the EI of the returned
point on each frozen model. Higher EI is better.

| Replacement | Higher EI | Tied | Lower EI | Geometric mean EI ratio |
| --- | ---: | ---: | ---: | ---: |
| 0.35 times a uniform weight times the difference of two peers, added to x | 39 | 3 | 38 | 1.021× |
| Independent uniform perturbations within ±0.1 | 37 | 3 | 40 | 0.981× |
| Quarter the usual weight | 17 | 49 | 14 | 0.995× |
| Signed weight in [−0.5, 0.5) | 39 | 26 | 15 | 1.045× |

The [signed proposal](https://github.com/Eignex/combo/commit/a52eaa6083cdc0fe52407d57dccd48c92ad43fee)
improved EI by more than 5% on 25 histories and lost more than 5% on
four. We selected it for a second end-to-end screen because a higher
acquisition score alone does not establish lower regret.

Job 20665 used fresh shifts 9705–9708 at 100 trials with the same mix.

| Function | Baseline gap | Signed gap | Baseline real part | Signed real part | Signed wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sphere | 0.0558 | 0.0666 | 0.0191 | 0.0362 | 2/4 |
| Büche–Rastrigin | 0.0839 | 0.0953 | 0.0605 | 0.0613 | 1/4 |

Mean final gap rose from 0.0699 to 0.0810. Mean area increased from
0.2036 to 0.2212. Sphere area rose from 0.1804 to 0.2400, exceeding
the 0.02 allowance. Median paired time was 0.995× baseline.

Job 20666 used the same four screening tasks as job 20663 with seeds
9703–9704. At 50 trials, mean error fell from 10.628% to 10.612% with
11 wins, three ties and ten losses. Mean error across the trajectory
rose from 11.081% to 11.107%. Median paired time was 0.995× baseline.

Neither candidate qualified for confirmation. We retained the existing
mixed Klause moves as the only implementation. The small final HPO
differences did not justify the synthetic regressions.

### Trace validation for the five campaigns

All 9,024 post-center suggestions from the five jobs replayed successfully.
Each Combo suggestion used 448 scores. Neither designer repeated a point.
The standalone evaluator matched all 288 checks against YAHPO Gym 1.0.2.

## Mixed GP fitting and Klause moves

### What changed

The earlier [mixed comparison](#mixed-bbob-comparison-with-vizier) used
one GP length scale per feature. At 50% categorical, ten one-hot groups
and ten real variables create 110 features. The 24 coordinate-search
trials test two directions for just the first 12 features. This leaves
all real scales and the signal variance at their initial values.

The [mixed recipe](../docs/guide.md) fits two shared length scales and
a signal variance within those same 24 trials. One of four Klause walks
starts from the highest-scoring history guide. Each scan can change a
label atomically or hold all labels fixed while changing real coordinates.
Completed assignments are still excluded. Both changes now apply automatically
to the independent mixed spaces in this comparison.

### Held-out comparison with the original Combo recipe

The combined recipe reduced mean final regret by **83% on Sphere** and
**72% on Büche–Rastrigin**. It won 19 of 20 pairs at trial 100. Lab job
20626 used ten new shifts (9601–9610) per function, with ten categorical
and ten real variables. The only loss was Büche–Rastrigin on shift 9601,
where the gap rose from 0.1147 to 0.1249.

Gap is the fraction of the initial distance in objective value to the
known optimum still remaining. Area averages this gap over all trials,
including the common center. Both columns report means across shifts.
Time is the median paired ratio of mixed to original total suggestion
time, including cold compilation and refitting. It excludes process
startup, objective evaluation and recording observations.

| Task | Categorical | Original gap | Mixed gap | Original area | Mixed area | Mixed wins | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sphere | 50% | 0.4152 | 0.0708 | 0.5241 | 0.2532 | 10/10 | 1.015× |
| Büche–Rastrigin | 50% | 0.2801 | 0.0785 | 0.4528 | 0.2429 | 9/10 | 1.045× |

The paired mean change in final gap (mixed minus original) was −0.3444
on Sphere and −0.2016 on Büche–Rastrigin. The respective 95% bootstrap
intervals were [−0.4125, −0.2777] and [−0.2775, −0.1179]. Median time
for 99 suggestions rose from 26.35 to 26.83 seconds on Sphere and from
25.64 to 26.55 seconds on Büche–Rastrigin.

Both kinds of variables improved. Holding the final incumbent's labels
fixed and setting the real coordinates to their optimum left mean gaps
of 0.0263 on Sphere and 0.0234 on Büche–Rastrigin. Real coordinates
accounted for most of the remaining regret on these two functions.

### Screening across categorical shares

Lab job 20623 used the same four shifts (9501–9504) across all six
settings. Both functions passed the [confirmation criteria](SEARCH.md#compare-mixed-bo-recipes)
at 50% categorical. All 24 pairs improved at trial 100, but the gains
could take time. At 75% categorical, mean Büche–Rastrigin gap at trial
25 rose from 0.2560 to 0.3073. Only the 50% mix had a held-out follow-up.

| Task | Categorical | Original gap | Mixed gap | Original area | Mixed area | Mixed wins | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sphere | 25% | 0.4579 | 0.0177 | 0.5611 | 0.1953 | 4/4 | 1.038× |
| Sphere | 50% | 0.2981 | 0.0459 | 0.4095 | 0.2147 | 4/4 | 1.022× |
| Sphere | 75% | 0.2266 | 0.0858 | 0.3031 | 0.2141 | 4/4 | 0.981× |
| Büche–Rastrigin | 25% | 0.1926 | 0.0255 | 0.2679 | 0.1263 | 4/4 | 1.025× |
| Büche–Rastrigin | 50% | 0.1797 | 0.0289 | 0.2960 | 0.1328 | 4/4 | 1.029× |
| Büche–Rastrigin | 75% | 0.2453 | 0.0814 | 0.3101 | 0.2426 | 4/4 | 1.034× |

Both jobs ran [the same build](https://github.com/Eignex/combo/commit/5b296ac53a1e007c487d17f29e38ce7a81e74a70)
with both recipes in each worker attempt. All 44 pairs completed. We
verified the executed recipes and shared inputs, replayed all 8,712
suggestions and found no repeated points. Each suggestion used exactly
448 acquisition scores. An earlier preparation attempt (20618) failed
because separately packaged runtimes differed. We cancelled the retry
and retained its cost. It contributed no measurements.

### Same shifts as the Vizier comparison

These are exploratory results on seeds 9401–9405 from job 20572.
The first two seeds informed the recipe. For each of the 10 histories,
we first froze EI after 25, 50, 75 and 99 observations. Replacing half of
the 64 independent starts with real perturbations around high-scoring
history guides improved the best EI in all 40 searches. Median best EI
was 6.16 times the original at 448 scores. This diagnostic tested the
starting points. The combined recipe instead reserves a full walk for
one guide and keeps all 64 independent starts.

We then reran the BO loops from the common center. The table gives mean
normalized regret and mean area through trial 100 over five shifts per
function, with 10 categorical variables out of 20. The original Combo and
Vizier rows use archived suggestions. The three other rows use local
reruns of the same objectives, with each change in isolation and together.
We replayed all 2,970 new suggestions. All used 448 scores and none
repeated a full point. These runs support a quality comparison only.

| Configuration | Sphere gap | Sphere area | Büche–Rastrigin gap | Büche–Rastrigin area |
| --- | ---: | ---: | ---: | ---: |
| Original Combo | 0.3318 | 0.4193 | 0.2368 | 0.4311 |
| Grouped GP only | 0.2477 | 0.3641 | 0.1485 | 0.3324 |
| Mixed moves only | 0.4125 | 0.4815 | 0.1629 | 0.3046 |
| Grouped GP and mixed moves | 0.0925 | 0.2980 | 0.0609 | 0.1745 |
| Vizier GP-UCB-PE | 0.0603 | 0.2898 | 0.0292 | 0.1466 |

The combined recipe beat the original Combo in nine of ten studies and
Vizier in three. Vizier retained the lower mean final regret on both
tasks. On Sphere, the combined recipe also had worse early area than
the original Combo (0.6693 versus 0.5677 through trial 25).

Among 750 proposals in trials 26–100, the original search reused a full
categorical assignment zero times, including with grouped GP fitting.
Mixed moves alone raised this to 738 and worsened Sphere regret.
Combining the changes gave 77 revisits, compared with Vizier's 69.
This interaction is why the default pairs the two changes. The
[historical comparison](SEARCH.md#compare-mixed-bo-recipes) pins the last
measured build with both arms.

## Mixed BBOB comparison with Vizier

Combo spent less time making suggestions. Vizier achieved lower final
regret on all ten 100-trial runs. The continuous-box results below do
not establish comparable sample efficiency on mixed spaces.

The [paired protocol](SEARCH.md#compare-mixed-bbob-spaces-in-the-lab)
compares [Combo bab4d43](https://github.com/Eignex/combo/commit/bab4d435a8abc55d7416ef873d9e7295b3636b58)
GP/EI using Klause with Google Vizier 0.1.24 GP-UCB-PE. Lab job 20572
ran 50% categorical at 100 trials. Job 20573 ran 25% and 75% at 25 trials.
Both used seeds 9401–9405 and the same two 20D functions. Each pair ran
sequentially within one Linux x86-64 worker attempt. Even seeds ran
Vizier first. The same seeds recur across mixes, so these rows are
correlated. Five shifts per function provide exploratory evidence.

The designers share the center and the number of objective evaluations.
Combo has a 448-score cap per suggestion. Vizier uses the standard
75,000-score Eagle budget and power-of-two trial padding. The comparison
includes differences in GP fitting, acquisition, candidate generation,
search budget and runtime. It cannot isolate the effect of Klause or
quantify a change from the previous Combo version.

### Regret at trial 25

The gap is the best observed cost minus the exact mixed-space optimum,
divided by the initial gap. Area is the average gap through the indicated
trial, including the center. Lower is better for both. Tables report
means over five pairs. Wins count lower final gap by seed. The 50% rows
use the first 25 trials of the longer runs.

| Task | Categorical | Combo gap | Vizier gap | Combo area | Vizier area | Combo wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sphere | 25% | 0.6045 | 0.3878 | 0.7261 | 0.6164 | 1/5 |
| Sphere | 50% | 0.4678 | 0.4530 | 0.5677 | 0.6423 | 3/5 |
| Sphere | 75% | 0.3469 | 0.3231 | 0.4793 | 0.5693 | 2/5 |
| Büche–Rastrigin | 25% | 0.6561 | 0.1799 | 0.8033 | 0.5507 | 0/5 |
| Büche–Rastrigin | 50% | 0.4208 | 0.1258 | 0.7353 | 0.4196 | 0/5 |
| Büche–Rastrigin | 75% | 0.5478 | 0.3023 | 0.6893 | 0.4861 | 1/5 |

Combo had lower regret in 7 of 30 pairs at trial 25. It took less
suggestion time in all 30 pairs at their respective horizons. Among
the 20 studies ending at 25 trials, the median paired speedup was 35.2×.
All 30 rows completed successfully. We replayed all 2,940 post-center
suggestions against the objectives and checked the recorded incumbents.

### Regret and time at trial 100

Each study includes one shared center and 99 suggestions. Times are
median total suggestion seconds across all five seeds, including cold
compilation and refitting. They exclude simulator time, process startup,
and recording observations. Speedup is the median of the five paired
Vizier/Combo time ratios. Neither designer repeated a point.

| Task, 50% categorical | Combo gap | Vizier gap | Combo area | Vizier area | Combo s | Vizier s | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sphere | 0.3318 | 0.0603 | 0.4193 | 0.2898 | 26.4 | 1,623.7 | 59.4× |
| Büche–Rastrigin | 0.2368 | 0.0292 | 0.4311 | 0.1466 | 26.5 | 1,692.9 | 63.6× |

Vizier had both lower final regret and lower area in all ten long pairs.
On Sphere, Combo won three of five pairs at trial 25 and none by trial
100. The speed advantage matters most for inexpensive evaluations.
When trials are expensive, the larger remaining gap matters more.

### Where improvement stalled

These objectives are separable. Setting all continuous variables to
their optimal values in the final incumbent leaves only the categorical
part of the gap. The real component is the remainder. For each proposal
in trials 26–100 we also counted how many categorical coordinates differed
from its closest earlier trial, ignoring the continuous coordinates.
The last column reports the mean of this minimum Hamming distance out
of ten categorical coordinates per trial.

| Task | Designer | Categorical gap | Real gap | Differing coordinates |
| --- | --- | ---: | ---: | ---: |
| Sphere | Combo | 0.1514 | 0.1804 | 5.14 |
| Sphere | Vizier | 0.0389 | 0.0213 | 1.56 |
| Büche–Rastrigin | Combo | 0.0636 | 0.1731 | 5.07 |
| Büche–Rastrigin | Vizier | 0.0136 | 0.0155 | 2.05 |

Combo spent all 448 acquisition scores in every long suggestion. It never
reused a previous categorical assignment in trials 26–100. Vizier did so
69 times across those 750 proposals, while changing real coordinates.
Both parts of the final gap were larger for Combo. A useful next test
would hold the fitted acquisition fixed and compare candidates obtained
by refining real variables around good categorical assignments with
the current mixed search. These traces alone cannot distinguish the
effects of the acquisition landscape from the search policy.

## Categorical simulations from the Vizier paper

The [categorical runner](SEARCH.md#compare-categorical-simulators-from-the-vizier-paper)
uses Google Vizier 0.1.24's own simulators for two problems from
[Figure 9](https://arxiv.org/html/2408.11527v1#S4.SS3). PestControl has
25 decisions with five choices each. Contamination has 25 Boolean
decisions. Both model sequential interventions. Neither needs a dataset.
Combo used GP/EI and Klause's bounded backtracking for discrete spaces.
These runs do not measure the four-axis local search used on mixed and
continuous problems.

Each study had 25 trials including the common center. Within a pair both
arms saw the same seeded simulator and hidden per-coordinate permutation.
The full designers ran sequentially on one logical CPU per pair on a
shared host. Vizier used power-of-two trial padding and reused the Eagle
optimizer object across seeds. The simulator ran outside the suggestion
timer. We replayed every proposal against the simulator to verify its
cost and the running minimum. The paper normally uses 100 trials and 20
repeats, so these results are exploratory.

### Short Eagle search

Eagle had a budget of 450 scores. Combo scored an average of 114.3 points
per suggestion on PestControl and 147.5 on Contamination. Backtracking
can exhaust its decision budget before the 448-score cap. These are
comparisons at equal numbers of objective evaluations. Repeats count.

The table reports mean final best cost and mean best-so-far cost over
the trajectory, including trial one. Lower is better. No optimum is
assumed. Wins count lower final cost over seeds 9301–9303. Timing is
median wall seconds for all 24 suggestions across the two studies after
the first, with arm order reversed in the second study. The small sample,
host load and JIT compilation limit the precision of the timing estimates.

| Task | Combo best | Vizier best | Combo trajectory | Vizier trajectory | Combo wins | Combo s | Vizier s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PestControl | 16.5555 | 16.4135 | 16.9082 | 16.8585 | 1/3 | 6.25 | 51.05 |
| Contamination | 22.2867 | 22.2267 | 22.5744 | 22.5624 | 2/3 | 1.86 | 53.78 |

Combo took less suggestion time in all six pairs. Vizier had slightly
lower mean costs on both tasks. It repeated 32 of 72 PestControl and
26 of 72 Contamination suggestions. Combo's repeat policy excluded
previous points. The optimizers tied on paired final-cost wins.

### Standard Eagle search

We repeated seed 9301 in fresh processes at 75,000 Eagle scores. Both
timings now include cold compilation. The Combo trajectories are the
same as for seed 9301 above. Each row represents just one pair.

| Task | Combo best | Vizier best | Combo trajectory | Vizier trajectory | Combo s | Vizier s | Vizier repeats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PestControl | 16.7636 | 15.5904 | 17.2366 | 17.2175 | 12.63 | 407.72 | 1/24 |
| Contamination | 21.9300 | 22.5100 | 22.5348 | 23.0268 | 3.02 | 331.43 | 1/24 |

## Full GP/EI versus Vizier GP-UCB-PE

The [comparison harness](SEARCH.md#compare-the-full-vizier-gp-ucb-pe-designer)
compares [Combo e2054f2](https://github.com/Eignex/combo/commit/e2054f29efeea8489d7d02dffc6c8cf53c1e5896)
with the open-source `VizierGPUCBPEBandit` in google-vizier 0.1.24. Both
designers fit their own GPs, select their own points and receive the
objective values of those points. Combo uses expected improvement and the
seeded Klause search with 448 scores. Vizier uses GP-UCB-PE with its own
warping, five L-BFGS-B starts, trust region and Eagle search.

Each pair starts with the same eight uniform points in a continuous unit
box and makes 25 sequential suggestions. Both objectives have minimum zero.
Final regret is the best loss so far divided by the best initial loss.
Area is the average of this ratio over the 25 steps. Lower is better for
both metrics. Repeated suggestions use an evaluation.

Times include all fitting, compilation and acquisition search inside
`suggest(1)`. They exclude startup, initial design, objective evaluation
and recording observations. Vizier returns coordinates to the host before
the timer stops. Each pair used the same single logical CPU on a shared
Linux x86-64 machine. Vizier ran first. Host load varied over time and the
measurements used different cores across comparisons. Treat speed ratios
as local measurements. The JVM used JDK 25 with one active processor.
Python 3.11 used JAX 0.10.2 on CPU with 64-bit arithmetic, JAXopt 0.8.5,
Equinox 0.13.8 and tfp-nightly 0.26.0.dev20261222. This matches the Eagle
probe environment, with a newer Equinox than the Vizier JAX extra pins.

### Stock designer

A fresh process per dimension ran the smooth objective at seed 9301
with no trial padding and the standard 75,000-score Eagle budget.
The times are total wall seconds for all 25 suggestions, including JIT
compilation as history shapes change. Each row represents one pair.

| D | Combo s | Vizier s | Combo regret | Vizier regret | Combo area | Vizier area |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 3.00 | 431.44 | 0.0928 | 0.1657 | 0.2430 | 0.4693 |
| 32 | 4.06 | 860.22 | 0.4078 | 0.6945 | 0.4884 | 0.7566 |
| 64 | 2.21 | 883.09 | 0.5805 | 0.5355 | 0.6418 | 0.6372 |

### Padded studies with optimizer reuse

To reduce compilation overhead, the next comparison uses Vizier's
power-of-two trial padding and reuses the stateless Eagle optimizer
object for identical boxes. Each search initializes a fresh population.
Reusing the object reproduced all 80 coordinate vectors checked against
padded runs with fresh optimizer objects. Padding itself changed the
8D stock trajectory on the second suggestion.

We ran the smooth and rotated objectives with seeds 9301–9303, in seed
order with smooth first. Each dimension and search budget used a new
pair of processes. Regret and area are means over all six pairs per row.
The timing columns give the median total suggestion time per study over
the five studies after the first in each process. These times still include
any further JIT compilation. Speedup is the median of the five paired
time ratios. Cold and later studies can use the same initial coordinates
as other comparisons, so results across tables are not independent.

#### Standard Eagle search budget

| D | Combo s | Vizier s | Speedup | Combo regret | Vizier regret | Combo area | Vizier area |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.78 | 91.21 | 130.9× | 0.1026 | 0.2351 | 0.2731 | 0.6018 |
| 32 | 0.51 | 150.41 | 295.9× | 0.3673 | 0.3831 | 0.4687 | 0.5431 |
| 64 | 0.47 | 153.37 | 330.2× | 0.4217 | 0.4951 | 0.5116 | 0.6172 |

Combo finished with lower regret in 12 of 18 pairs and lower area in
16 of 18. Neither optimizer repeated a suggestion.

#### Approximately matched acquisition budgets

Eagle used 450 search scores in batches of 25. Vizier also scores prior
points. Combo includes historical guides in its budget of 448.

| D | Combo s | Vizier s | Speedup | Combo regret | Vizier regret | Combo area | Vizier area |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.65 | 52.25 | 81.0× | 0.1026 | 0.3518 | 0.2731 | 0.5910 |
| 32 | 0.89 | 36.13 | 42.8× | 0.3673 | 0.8813 | 0.4687 | 0.9184 |
| 64 | 1.34 | 58.19 | 44.7× | 0.4217 | 0.8475 | 0.5116 | 0.9208 |

Combo finished with lower regret in 18 of 18 pairs and lower area in
18 of 18. Vizier repeated 77 of its 450 suggestions. Combo repeated none.

## Extending Cholesky factors during GP tuning

The baseline is the [covariance cache](https://github.com/Eignex/combo/commit/a0851ad32886090e24f99dfee0df8228b204fa4b).
The default GP still scores 25 candidates. When feature rows are appended,
a candidate with matching kernel, length scales, signal variance, observation
noise and jitter can reuse its previous factor. Kumulant solves for the
cross block and factors the Schur complement. Appending one point to a
matching factor costs quadratic time in the size of the history. The fit
recomputes the mean, response solve and likelihood on the new data.

The selected model always uses a full factorization. If an extended candidate
wins, the fitter rebuilds that candidate and caches its fresh factor. This
keeps prediction arithmetic consistent for fixed parameters. Candidate
scores can still round differently near ties. A failed extension falls back
to full factorization with the original jitter schedule.

The surrogate retains one generation of at most 64 candidate entries.
Kumulant stores dense factors, so the factor cache allows 16 MiB of matrix
storage. This holds 25 factors through 289 observations and eight at 512.
The previous and next generations can coexist during a fit. Learned noise,
explicit row variances, zero noise and fixed hyperparameters use the 8 MiB
packed covariance cache. The optional Gram path bypasses both caches.

### Full BO replay

The [GP/EI replay](SEARCH.md#gp-refitting-probes) used the seeded Klause arm
on smooth and rotated objectives, seeds 9301–9303, eight initial points and
200 suggestions at 448 scores each. All 3,600 suggestions matched the
baseline in coordinates, loss, running best and score count. Regret and
normalized area were identical. Of 103,999 batch maxima, 25 differed by
less than 10⁻¹⁷ in absolute value.

Each dimension ran two JDK 25 JVMs on the same logical CPU, alternating
which build ran first per pair. These are median paired changes across
six runs, including the first run in each JVM. CPU and allocated bytes
cover the calling thread. Suggestion time includes fitting and acquisition
search. The shared Linux host had variable load, so wall time is less
reliable than CPU time.

| Dimensions | Fit CPU | Suggestion CPU | Suggestion wall time | Allocated bytes per suggestion |
| ---: | ---: | ---: | ---: | ---: |
| 8 | −78.1% | −49.4% | −37.2% | −50.0% |
| 32 | −73.1% | −38.9% | −24.2% | −45.5% |
| 64 | −68.6% | −29.8% | −26.4% | −40.4% |

At 64 dimensions, the median fraction of suggestion CPU spent fitting fell
from 45% to 20%. The frozen Eagle benchmark excludes fitting.

### Appending observations

The [fit-only probe](#memory-and-longer-histories) used two random uniform
histories per shape, with four successive single-row appends after each
initial fit. Times are medians across the eight appends. Each pair matched
on log marginal likelihood and parameter hash. The advantage narrowed as
fewer factors fit in memory.

| Dimensions | Initial rows | Covariance cache | Factor cache | CPU change |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 200 | 39.7 ms | 7.4 ms | −81.4% |
| 32 | 200 | 39.8 ms | 8.6 ms | −78.4% |
| 64 | 200 | 61.2 ms | 33.9 ms | −44.6% |
| 128 | 200 | 133.3 ms | 116.1 ms | −12.9% |
| 64 | 408 | 409.7 ms | 283.8 ms | −30.7% |
| 64 | 512 | 724.8 ms | 623.8 ms | −13.9% |
| 128 | 512 | 1,049.6 ms | 975.1 ms | −7.1% |

In a separate check, five seeded uniform histories (70–74) grew from 24 to
36 observations at each of 2, 8, 32, 64, 128 and 256 dimensions. All 390
fits matched independently fitted models exactly on parameters and log
marginal likelihood.

## Reusing GP training covariance

The default GP evaluates the same 25 candidates as
[2314e14](https://github.com/Eignex/combo/commit/2314e14ed151c9063ddf952651c2b700426389b2).
For candidates with matching kernel, length scales and signal variance, it
reuses noiseless covariance for an unchanged prefix of feature rows.
Each fit uses current responses, observation noise and jitter, and performs
a full Cholesky factorization.
Retries restore the original diagonal instead of copying the entire matrix.

### Paired GP/EI replay

The local comparison ran the seeded Klause arm on smooth and rotated objectives
with seeds 9301–9303, eight initial observations, then 200 suggestions at 448
scores each. All 3,600 suggestions matched exactly in coordinates, loss,
running best and score count. All 103,999 per-batch maximum scores matched
in the paired run.

A second replay with the packaged build ran all dimensions in one JVM.
It reproduced every suggestion and regret value. In two cases, 43 batch
maxima differed by at most 4.71 × 10⁻¹⁶ in absolute value. Repeating those
cases with a fresh JVM per dimension restored exact agreement.

The table reports median paired reductions across six runs per dimension.
Two single-processor JDK 25 JVMs alternated order on the same logical CPU
within each dimension, including the first run in each JVM. Both builds used
the same measurement code. CPU time covers the calling thread. Suggestion time
includes fitting and acquisition search, excluding objective evaluation.
Wall time is sensitive to load on this shared Linux x86-64 host.

| Dimensions | Fit CPU | Suggestion CPU | Suggestion wall time | Allocated bytes per suggestion |
| ---: | ---: | ---: | ---: | ---: |
| 8 | −38.6% | −27.1% | −20.2% | −10.4% |
| 32 | −60.5% | −44.8% | −38.9% | −9.5% |
| 64 | −70.7% | −50.6% | −41.7% | −8.6% |

At 64 dimensions the median fraction of suggestion CPU spent fitting fell
from 73% to 43%. The [frozen Eagle comparison](#equal-work-frozen-search-against-vizier-eagle)
excludes GP fitting, so these savings apply to the BO loop only.

### Memory and longer histories

Each surrogate retains a feature snapshot and at most 64 parameter keys with
a combined 8 MiB limit on packed covariance values. During a fit the previous
and next snapshots can coexist. With 25 distinct candidates, all triangles
fit through 290 observations. The cache holds 12 at 410 observations and
eight at 512. Other candidates use fresh covariance, as do fits using the
optional Gram path. Factorization still takes cubic time in the observation
count.

A separate fit-only probe used two random uniform histories per shape
(seeds 7401 and 7402). Each JVM fit the initial history, then added one row
at a time for four more fits. The table shows median calling-thread CPU
time across the eight appends per shape. The JVMs ran in alternating order
on one logical CPU. Log marginal likelihoods and parameter hashes matched.

| Dimensions | Initial rows | Before | With reuse | CPU change |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 200 | 125.7 ms | 57.5 ms | −54.2% |
| 64 | 408 | 540.6 ms | 359.7 ms | −33.5% |
| 64 | 512 | 835.3 ms | 692.1 ms | −17.1% |
| 128 | 200 | 194.2 ms | 122.2 ms | −37.1% |
| 128 | 512 | 1,251.7 ms | 1,006.8 ms | −19.6% |

## Wider Klause searches and longer BO studies

The search now reads immutable coordinates directly, packs a fresh matrix for
each acquisition batch and reuses successful box checks for unchanged history
objects. Direct GP covariance uses exact reciprocal multiplication for normal
power-of-two length scales and division otherwise.

### Speed and replay checks

The reference was [7238755](https://github.com/Eignex/combo/commit/72387559075d5456fa6a0e047a6c875791a0fc03).
These local comparisons used JDK 25 on a shared Linux x86-64 machine. Two warm
JVMs alternated on one logical CPU. Each search cell used four blocks of 13
seeds with three warmup calls per block. The timing fixture extended the
NumPy seed-42 stream to 8,192 entries. The table shows changes in median
calling-thread CPU time and allocated bytes per frozen GP-UCB maximization.
All 364 pairs returned the same coordinates and consumed the full score budget.

| Dimensions | Scores | CPU change | Allocation change |
| ---: | ---: | ---: | ---: |
| 8 | 450 | −0.1% | −4.9% |
| 32 | 450 | −4.6% | −8.9% |
| 64 | 450 | −4.1% | −11.5% |
| 128 | 450 | −5.5% | −13.5% |
| 256 | 450 | −10.0% | −14.1% |
| 64 | 2,000 | −1.0% | −12.9% |
| 128 | 2,000 | −6.6% | −15.4% |

In a separate 20-fit comparison per shape, fitting the default Matérn GP on
208 observations took 0.4%, 6.6%, 10.4% and 12.1% less median CPU time at
8, 32, 64 and 128 dimensions respectively. Log marginal likelihoods matched.

Production GP/EI replay used the smooth and rotated objectives at 8, 32 and
64 dimensions with seeds 9301–9303, eight initial observations, then 200
suggestions at 448 scores each. All 3,600 suggestions matched in coordinates,
loss, running best and score count. History growth was expensive. At 64D
the median suggestion took about 13 ms over steps 1–25, 54 ms over steps
76–100 and 169 ms over steps 176–200. These are medians of the six within-run
medians. Refitting accounted for about 71% of total suggestion time at 64D.
These wall times include variable host load.

### Equal-work frozen search against Vizier Eagle

The [wide pilot](SEARCH.md#local-probes) compared the current four-start
recipe against google-vizier 0.1.24 with JAX 0.10.2, 64-bit arithmetic and
batches of 25. Each row uses seeds 0–20 on a single shared 32-point posterior.
The table reports median warm wall time for the optimizer call without batch
logging, data fitting or compilation, and median UCB rescored in Python
(higher is better). Both runtimes used the same logical CPU. Treat the times
as descriptive because the host was busy and the scoring kernels differ.

| Dimensions | Scores | Klause ms | Eagle ms | Klause UCB | Eagle UCB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 450 | 6.21 | 4.60 | 3.2167 | 3.1841 |
| 64 | 450 | 10.96 | 6.36 | 2.6200 | 2.7192 |
| 128 | 450 | 18.87 | 10.76 | 2.2344 | 2.4033 |
| 256 | 450 | 29.12 | 13.07 | 2.0293 | 2.1165 |
| 32 | 2,000 | 29.41 | 25.48 | 4.6759 | 4.1377 |
| 64 | 2,000 | 54.00 | 37.23 | 3.5520 | 3.1603 |
| 128 | 2,000 | 70.44 | 39.91 | 2.7615 | 2.6769 |
| 256 | 2,000 | 132.94 | 67.84 | 2.2803 | 2.2998 |

Eagle was faster in every row. At 450 scores it also achieved higher median
UCB from 64D upward. At 2,000 scores Klause led on median UCB through 128D.

### Closed-loop regret against Eagle

The [closed-loop comparison](SEARCH.md#compare-longer-bo-trajectories-with-eagle)
used seeds 9401–9403 per family and dimension. Each pair started with the same
eight observations, then made 200 sequential suggestions per arm with 450
scores per suggestion. Both updated the same fixed-parameter RBF GP-UCB
model on their own observations. Klause scored historical guides within its
budget. Eagle started each search with a fresh population. The Python scorer
reproduced 108 logged Klause history batch maxima within 2e-12.

The table reports mean best loss divided by the best initial loss at each
checkpoint. Lower is better. Area averages this ratio over all 200 steps.

| Family | D | Klause 25 | Eagle 25 | Klause 100 | Eagle 100 | Klause 200 | Eagle 200 | Klause area | Eagle area |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Smooth | 8 | 0.0881 | 0.1362 | 0.0002 | 0.0828 | 0.0002 | 0.0643 | 0.0670 | 0.1352 |
| Smooth | 64 | 0.9547 | 1.0000 | 0.4610 | 0.7601 | 0.3275 | 0.6582 | 0.6072 | 0.8051 |
| Smooth | 128 | 0.9706 | 1.0000 | 0.8313 | 0.9313 | 0.5008 | 0.8821 | 0.7843 | 0.9376 |
| Rotated | 8 | 0.0794 | 0.1599 | 0.0231 | 0.0757 | 0.0229 | 0.0638 | 0.0919 | 0.1564 |
| Rotated | 64 | 0.9981 | 0.9944 | 0.6337 | 0.9815 | 0.3423 | 0.9508 | 0.7127 | 0.9799 |
| Rotated | 128 | 1.0000 | 1.0000 | 0.9253 | 1.0000 | 0.5032 | 0.9761 | 0.8096 | 0.9921 |

Klause had lower final loss and lower regret area in all 18 pairs. The
difference emerged late at 128D. On the rotated problem neither arm improved
the initial best in the first 25 steps. Three seeds per case on two quadratics
give limited evidence. These runs compare acquisition search strategies under
a shared GP recipe. They do not compare the two complete BO products or their
end-to-end latency.

## Default Klause acquisition search

The four-start recipe met the held-out regret criterion on all six families that
qualified. Boundary failed screening. Against the previous general optimizer, mean
normalized regret area fell on all six confirmed families. Five paired intervals
excluded zero. Rotated was the exception. Against dense multistart the six means
also fell, but every interval included zero.

This is an architectural switch to Klause. The boundary miss and latency relative
to dense multistart remain open performance issues. The experiment does not
establish the earlier 20× frozen-search target.

[Revision 0daa79e](https://github.com/Eignex/combo/commit/0daa79e3b3a25dfd4aa159ec50c939ad3153c2e1)
moved single-point GP and forest acquisition search to Klause. The historical
general and dense multistart implementations run only in the benchmark. Each
paired row ran all three arms on the same worker attempt in rotating order, with
the same eight initial observations in eight dimensions. These results cover GP
expected improvement on independent boxes. They do not measure forest,
constrained, or joint-batch regret.

Klause CBLS starts from up to four ranked points, including historical guides. A
12-move scan mixes coordinate changes and interpolation toward other seeds. Fresh
initialization includes one corner per 16 draws. Excluded points guide the walk
but cannot win. Only checked initial candidates and reported Klause incumbents are
eligible.

### Screening

Job 20404 ran 70 paired cases with 25 further evaluations per arm, using seeds
7101–7110. The trace audit checked all 5,250 suggestions and initial observations.
Every coordinate was in bounds and no arm repeated an assignment within a study.

Lower normalized regret area is better. The screen required a mean increase of at
most 0.02 and a median paired p95 latency ratio at most 1.10 against general
search.

| Family | General | Dense | Klause | Klause minus general | Qualified |
| --- | ---: | ---: | ---: | ---: | --- |
| Boundary | 0.2106 | 0.2063 | 0.2881 | +0.0775 | No |
| Multimodal | 0.5229 | 0.5665 | 0.5234 | +0.0005 | Yes |
| Noisy | 0.4758 | 0.4024 | 0.3648 | -0.1110 | Yes |
| Plateau | 0.4403 | 0.3839 | 0.2984 | -0.1419 | Yes |
| Rotated | 0.3258 | 0.2683 | 0.2836 | -0.0422 | Yes |
| Smooth | 0.2833 | 0.2481 | 0.2290 | -0.0544 | Yes |
| Sparse | 0.5382 | 0.3975 | 0.4361 | -0.1021 | Yes |

Boundary was the only miss. Klause placed a mean of 0.90 coordinates per
suggestion on a bound, compared with 2.17 for general and 2.22 for dense. This
suggests testing explicit moves to the bounds. The comparison also changes the
initialization and the search schedule, so it cannot isolate the cause.

### Held-out confirmation

Job 20405 ran 180 paired cases with 100 further evaluations per arm, using seeds
8101–8130. The trace audit checked all 54,000 suggestions and initial
observations. Every coordinate was in bounds and no arm repeated an assignment
within a study.

Each row gives Klause minus the reference. The acceptance criterion requires the
upper bound of the paired 95% interval against general to be below +0.02.
Intervals use 5,000 bootstrap resamples of histories within each family. Final
regret is the best latent loss in original units. Speedup is the reciprocal of the
median paired ratio of median end-to-end suggestion times.

| Family | Reference | Area change | Paired 95% interval | Final regret change | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| Multimodal | General | -0.0352 | [-0.0645, -0.0031] | -0.00151 | 9.64× |
| Noisy | General | -0.0485 | [-0.0926, -0.0025] | -0.00093 | 9.48× |
| Plateau | General | -0.0333 | [-0.0652, -0.0035] | +0.00000 | 16.64× |
| Rotated | General | -0.0144 | [-0.0373, +0.0084] | -0.00420 | 10.59× |
| Smooth | General | -0.0213 | [-0.0343, -0.0083] | -0.00007 | 12.31× |
| Sparse | General | -0.0782 | [-0.1722, -0.0007] | -0.00023 | 7.87× |
| Multimodal | Dense | -0.0002 | [-0.0296, +0.0271] | +0.00140 | 0.57× |
| Noisy | Dense | -0.0419 | [-0.0916, +0.0087] | -0.00028 | 0.65× |
| Plateau | Dense | -0.0055 | [-0.0318, +0.0197] | +0.00000 | 0.60× |
| Rotated | Dense | -0.0056 | [-0.0249, +0.0141] | -0.00248 | 0.57× |
| Smooth | Dense | -0.0134 | [-0.0285, +0.0015] | -0.00024 | 0.63× |
| Sparse | Dense | -0.0551 | [-0.1430, +0.0139] | -0.00016 | 0.55× |

Both jobs used Linux x86-64 and JDK 25. Klause scored exactly 448 distinct rows
per suggestion. The dense comparison is descriptive. Against general search,
Klause was 7.87–16.64× faster in confirmation and allocated 93–95% fewer bytes.
Against dense multistart, Klause took 1.55–1.81× as long and allocated 10–12% more
bytes.

Timings include model fitting and reservation. JVM warmup depends on execution
order. Across confirmation cases the median general-to-Klause latency ratio ranged
from 5.94× with Klause first to 16.76× with general first. Each arm ran first in
60 confirmation cases. These are measurements of the rotating-order study.

### Explicit endpoint moves

A local GP/EI comparison used the same eight-dimensional workloads and
eight initial observations with 25 further suggestions. The control was
[826767b](https://github.com/Eignex/combo/commit/826767bd63c408755e3b5cda0ed9f99290c79546).
Probing both endpoints of a random coordinate on every scan improved boundary
area by 0.1113 on seeds 9101–9110, but increased mean area on all six other
families. The default recipe therefore probes at the start and every four
accepted moves, using up to two of the existing 12 slots.

On 20 fresh histories per family (seeds 9201–9220), the spaced recipe reduced
mean final boundary regret from 0.01083 to 0.00504. Mean normalized regret area
across the seven families rose from 0.3586 to 0.3626. Changes below are spaced
minus control, with paired 95% bootstrap intervals. Only the boundary interval
excluded zero. Rotated and sparse exceeded the +0.02 screening margin on their
means. These local runs do not establish noninferiority across workloads.

| Family | Area change | Paired 95% interval |
| --- | ---: | ---: |
| Boundary | -0.0342 | [-0.0551, -0.0096] |
| Multimodal | +0.0166 | [-0.0384, +0.0736] |
| Noisy | -0.0153 | [-0.0887, +0.0628] |
| Plateau | +0.0029 | [-0.0635, +0.0722] |
| Rotated | +0.0327 | [-0.0096, +0.0762] |
| Smooth | +0.0026 | [-0.0400, +0.0490] |
| Sparse | +0.0225 | [-0.0807, +0.1151] |

Both recipes scored 448 distinct rows per suggestion. The audit matched
initial observations within each pair, recomputed losses and regret, and
found no repeats or out-of-bounds points in the 7,000 suggestions.

## Earlier dense search decision

The original study retained general search. Dense multistart met the held-out quality
criterion on six eight-dimensional GP/EI workloads. Smooth quadratics missed
screening, and acquisition search missed two performance targets. A study does
not know which synthetic objective family it resembles.

Use the recorded revisions to replay these measurements. The later unification
of single-point and joint search removed an extra random draw on acquisition
ties, which can change general-search trajectories for the same seed.

## Paired studies

The lab ran [99be48c](https://github.com/Eignex/combo/commit/99be48c1eb0eb6ca545bf71b52074c08916b0d39)
under the [predeclared rules](SEARCH.md). Each accepted case contains all arms in
one worker attempt. Screen 20236 ran 70 cases with 25 external evaluations after
eight common observations. Multistart had the lowest mean normalized regret
area across families. Its increase of 0.0252 on smooth quadratics exceeded
the screening margin of 0.0200. Confirmation 20239 compared general search and
multistart on the other six families, with 30 fresh histories per family and
100 further evaluations per history.

Differences are multistart minus general. Negative regret changes favor
multistart. The last column gives the median paired speedup of median
suggestion latency, including surrogate fitting and reservation.

| Family | Area change | Paired 95% interval | Final latent loss change | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Boundary | +0.0014 | [−0.0026, +0.0058] | −0.00018 | 9.8× |
| Multimodal | −0.0227 | [−0.0473, −0.0005] | −0.00169 | 11.0× |
| Noisy | −0.0309 | [−0.0698, +0.0064] | −0.00099 | 18.1× |
| Plateau | −0.0222 | [−0.0458, +0.0013] | −0.00052 | 17.1× |
| Rotated | −0.0164 | [−0.0333, +0.0003] | −0.00216 | 10.9× |
| Sparse | −0.0311 | [−0.0774, +0.0150] | −0.00044 | 9.3× |

All six upper bounds fell below 0.02. Only the multimodal interval excluded
zero. These are per-family bootstrap intervals. The median paired p95 latency
ratios ranged from 0.080 to 0.143. The studies evaluate the best latent loss
seen, including the initial design. They do not measure recommendation quality.

An independent trace audit recomputed the latent losses, incumbent updates
and work totals for 7,000 screening and 36,000 confirmation suggestions.
Every coordinate was within bounds. No arm repeated a binary64 point within
its suggestion sequence. Initial observations were absent from the traces,
so the audit cannot independently check exclusions against those observations.

The first requests (20233–20235) rejected 148 cases before scoring because
the lab attaches an input digest after planning. Their run records and costs
remain separate. All three campaigns were resubmitted in full with the
adapter fix. The search settings, workloads and seeds were unchanged.

## Frozen acquisition

Pilot 20237 ran 28 paired rows. Scale 20238 ran 50 rows with independent
histories and excluded guides. Both reused a fitted GP with 32 training
points. Each row measured three maximizations after warmup. The pilot has
one posterior per dimension, so search seeds are not independent histories.
The Python scorer verified all 336 returned pilot points within 1e-7.

| Dimensions | Pilot speedup | Pilot allocation reduction | With guides speedup | With guides UCB change |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 9.7× | 66.0% | 12.0× | −0.0000 |
| 8 | 20.1× | 82.9% | 28.9× | −0.0668 |
| 16 | 14.9× | 91.3% | 16.0× | −0.3690 |
| 32 | 33.1× | 95.1% | 17.4× | −0.3357 |
| 64 | — | — | 70.0× | −0.1979 |

The 8-dimensional pilot missed the 90% allocation reduction target and the
16-dimensional pilot missed the 20× speed target. General search achieved
higher average UCB. Its production schedule counts attempts plus guides,
whereas dense search budgets distinct scores including guides.

## Equal counts against Vizier

A separate local CPU replay compared the actual vectorized Eagle strategy
from google-vizier 0.1.24 with the three dense methods on the shared pilot.
The table reports median UCB over seven search seeds. Higher is better.
Each row used exactly the requested number of scores. The Python reference
checked the Combo probes and returned coordinates to an absolute tolerance
of 1e-7. The local runs use different scoring kernels and include varying
background load. Do not divide their times by lab measurements.

| Dimensions | Scores | Multistart | Population | Uniform | Eagle |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 450 | 1.6621 | 1.6620 | 1.6607 | 1.6614 |
| 8 | 450 | 2.5245 | 2.4694 | 2.1943 | 2.4421 |
| 16 | 450 | 4.3468 | 3.8989 | 3.7961 | 3.6426 |
| 32 | 450 | 3.3604 | 2.9594 | 2.8590 | 3.2648 |
| 8 | 2,000 | 2.6465 | 2.6457 | 2.2716 | 2.6341 |
| 16 | 2,000 | 5.2450 | 5.1549 | 3.8080 | 5.1400 |
| 32 | 2,000 | 5.1446 | 4.6669 | 3.0685 | 3.8137 |
| 32 | 10,000 | 5.3764 | 5.3419 | 3.4000 | 5.2969 |

At eight dimensions and 450 scores, local median latency was 75.8 ms for
multistart and 10.0 ms for Eagle. Matching acquisition quality at a given
count does not establish equal throughput or better BO studies.

## Implications for Klause

[Klause #5857](https://github.com/Eignex/klause/issues/5857) proposes a
shared nonlinear objective across engines. Combo supplies the negative
acquisition for minimization, fitted model, trial exclusions and coordinate
encoding. The prototype isolates the numerical search loop in Kotlin.

A local CPU probe rotated scoring widths over the same 768 eight-dimensional
points, including matrix packing and EI, excluding fitting and search. Across
seven measured passes, width 32 reduced median GP time per point from 5.46 to
4.30 microseconds at 32 observations. At 128 observations it took 16.49 versus
15.96 microseconds for scalar calls. Forest scoring improved by 8–12%.
Use available batches without delaying complete-search incumbents. GP
evaluation varied by up to 1.73e-14 across batch shapes, so recheck candidates
with the canonical scalar scorer before exchanging incumbents or deriving bounds.

## GP covariance follow-up

A separate local experiment against [cbe40b2](https://github.com/Eignex/combo/commit/cbe40b2224c82df52e9076142e99b7b23b7bc706)
measured column-wise distance accumulation and symmetric matrix construction.
With JDK 25, a single logical CPU and `-Xbatch`, the median calling-thread CPU
time per GP/EI score at width 32 fell from 3.45 to 2.26 microseconds for 32
observations and from 12.26 to 8.28 microseconds for 128. These are medians
of three JVM medians, with seven measured passes per JVM. Allocated bytes per
row were unchanged at that width. The [scoring replay](SEARCH.md#isolate-acquisition-scoring)
uses the same queries and batch schedule. An independent rerun through that
command reduced CPU time per score by 33.5% and 30.7%, respectively.

Short studies showed a tradeoff. In six fresh-JVM pairs with default
compilation, the median paired change in median suggestion latency was +7.6%.
The change in total suggestion time was +0.6%. With synchronous compilation,
the same short suite measured +10.4% in median latency. Two longer synchronous
pairs measured −12.0%. The short suite used 25 evaluations on smooth and rotated
eight-dimensional GP/EI workloads with seeds 3101–3103. The longer runs reused
the first two smooth histories for 100 evaluations. Each of the 500 paired
suggestions matched in coordinates and cumulative evaluations. These local
checks do not establish an end-to-end speedup or change the rollout decision.

## Direct distances and Koblas Gram products

The [covariance replay](SEARCH.md#isolate-gp-covariance-construction) at
[d7e6fce](https://github.com/Eignex/combo/commit/d7e6fce101443645829ca47ca39e65699de65355) compared
Combo's column-wise differences with Koblas SYRK for training covariance and
GEMM for 32-query batches. Five local JVMs used JDK 25, the owned Koblas
backend with the Vector API enabled, and synchronous compilation. Results
below are ratios of median calling-thread CPU times per matrix, taking the
median of ten passes within each JVM before aggregating across JVMs. A ratio
below one favors the Gram calculation.

| Features | Training rows | Matérn training | Matérn queries | RBF training | RBF queries |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 32 | 0.99 | 1.09 | 0.97 | 1.06 |
| 8 | 128 | 1.00 | 1.05 | 0.96 | 1.00 |
| 8 | 512 | 1.02 | 1.09 | 0.97 | 1.01 |
| 64 | 32 | 0.51 | 0.39 | 0.39 | 0.36 |
| 64 | 128 | 0.36 | 0.38 | 0.31 | 0.33 |
| 64 | 512 | 0.32 | 0.37 | 0.27 | 0.32 |

At 64 features the Gram calculation won every JVM comparison. It allocated
more in every shape, including 200,128 versus 32,816 bytes for 128 training
rows and 32 queries at 64 features. Maximum absolute entry disagreement was
3.78e-15 across the tested matrices. These local timings cover the original
uncentered Gram prototype on normalized inputs and one CPU backend. The
conditioning study below measures the centered implementation and includes
fitting and acquisition search.

## Sequential GP conditioning and centered covariance

Three seeded local studies per case compared full refactorization at
[d7e6fce](https://github.com/Eignex/combo/commit/d7e6fce101443645829ca47ca39e65699de65355),
block Cholesky extension, and extension with `useGramCovariance = true`.
Each case used five batches of four suggestions per seed on a smooth unit-box
objective. Each batch did one base fit and 768 acquisition evaluations with
dense multistart search. The timer covered `suggest(4)` through reservation,
excluding completion. All three versions returned identical coordinates for
all 660 measured suggestions across 11 cases, including exclusion-only controls.

The table reports median paired changes in calling-thread CPU time per batch
across seeds 1901–1903 and five rounds. Negative values mean lower cost.
Extension compares with full refactorization. Gram compares with extension
alone. At eight features both configurations use direct distances.

| Features | Initial rows | Fantasy | Hyperparameter trials | Extension | Additional Gram effect |
| ---: | ---: | --- | ---: | ---: | ---: |
| 8 | 32 | Mean | 0 | +5.6% | — |
| 8 | 128 | Mean | 0 | −15.6% | — |
| 8 | 128 | Mean | 24 | −5.6% | — |
| 8 | 128 | Constant | 0 | −20.2% | — |
| 8 | 512 | Mean | 0 | −40.2% | — |
| 64 | 32 | Mean | 0 | −3.5% | −16.7% |
| 64 | 128 | Mean | 0 | −17.9% | −37.8% |
| 64 | 128 | Mean | 24 | −3.1% | −48.6% |
| 64 | 128 | Constant | 0 | −14.1% | −35.5% |

With 512 rows, extension also reduced allocated bytes by 37.7%. With 64
features, the opt-in Gram path increased allocation by 15.6–28.3% over
extension alone. With 64 features, 128 rows, mean fantasies and 24 trials,
the two optimizations together reduced CPU time by 52.3% and increased
allocation by 23.3% compared with full refactorization.

The measurements used a shared Linux x86-64 host with JDK 25, the owned
Koblas backend, the Vector API and synchronous compilation. The original
baseline ran in a separate pass. At 128 rows, exclusion-only controls varied
by 4.6–6.8% between the baseline and extension with no conditioning work.
Small changes are inconclusive. Wall times were sensitive to contention.

A second check compared 40 predictions from each 128-row fit for Matérn and
RBF across ordinary, translated, clustered, repeated and noise-free inputs.
The original uncentered prototype showed up to 1.36e-7 scalar versus batch
mean disagreement on coordinates translated by 1,000. Centering both blocks
on the same training point reduced this to 2.49e-14 on those inputs. Across
the ten checks, centered and direct batch means differed by at most 3.82e-14.

## Four-axis Klause replay

The [box replay](SEARCH.md#replay-klauses-four-axis-search-on-real-boxes)
used Combo `1b02458517`, Klause `e031298f56`, a single pinned JVM thread
on a shared Linux x86-64 host and JDK 25. Each dimension used one frozen
32-row pilot GP, seven search seeds and a 448-row target. The following
medians use ordinary sample batches. Higher returned GP-UCB is better.
CPU is calling-thread time per search in milliseconds.

| Dimensions | Stock CBLS | Compact | Seeded | Four sequential | Dense | General | Seeded CPU | Dense CPU | General CPU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1.140 | 2.623 | 2.642 | 2.306 | 2.524 | 2.612 | 1.99 | 1.38 | 98.60 |
| 16 | 0.758 | 4.743 | 4.733 | 3.560 | 4.347 | 4.507 | 2.55 | 1.72 | 199.65 |
| 32 | 1.050 | 3.731 | 3.779 | 2.918 | 3.360 | 3.748 | 3.44 | 2.62 | 352.99 |

At 16 and 32 dimensions the stock real-step scan exhausted the budget
before the first descent step. In all 14 cases it made two scalar calls
and seven batches. Replacing the move source alone won 16 of 21 pairs
against dense multistart. Starting that walk from the best of 64 proposals
won 20 of 21 GP pairs and all 21 cheap quadratic pairs. The seeded GP runs
charged 448–462 rows, including scalar rechecks, versus 448 distinct dense
rows. Comparing only the best scores in the first 448 rows also gave the
seeded walk 20 GP wins. Its median paired CPU cost was 1.43 times dense
search. Four sequential starts lost all 21 GP pairs. They divided an already
small budget across walks and could not batch their proposals together.

A second JVM run enabled an experimental Klause callback that packs
factor-free real neighbors into a borrowed matrix. All 252 shared results
matched across runs on rows, calls, scalar counts, returned coordinates,
returned score and best score in the first 448 rows. Within that run the
42 paired stock controls also matched. The median paired reduction in stock
GP allocations was 26%, 31% and 39% at 8, 16 and 32 dimensions. For the
seeded walk the corresponding cross-run estimates were 16%, 19% and 22%.
Small time differences between JVM runs are inconclusive.

The shortest path to a study is the seeded source with ordinary batch
scoring. Keep the matrix callback optional. The replay has no pending
points, exclusions, constraints or model updates. It measures acquisition
maximization on a single history per dimension and cannot qualify a change
to the production default.

## Seeded four-axis BO studies

The first seeded recipe remained opt-in. The [four-axis recipe](SEARCH.md#seeded-four-axis-study)
met the held-out regret criterion on one of seven screened families. It showed
no clear improvement in regret over dense multistart in the held-out comparison.
The stronger frozen GP-UCB scores above did not predict better GP/EI studies.

Both jobs used [1220521](https://github.com/Eignex/combo/commit/12205216b916a145f07fe1840f5127c416be1e7a)
and ordinary Klause sample batches. General, dense multistart and seeded CBLS
ran in rotating order in each paired row. The three arms shared eight starting
observations in eight dimensions. Seeded and dense each scored exactly 448
distinct points per suggestion. Seeded used fresh starts and selected from
all validated proposals, including the last partial scan. Dense also used
history guides. General used its production schedule.

### Screening

Job 20374 ran 10 histories per family with 25 additional evaluations.
The table reports mean normalized regret area and the paired change from
general search. Smaller is better. All seven passed the p95 latency check.
Only boundary and multimodal met the area limit of +0.02.

| Family | General | Dense | Seeded | Seeded minus general |
| --- | ---: | ---: | ---: | ---: |
| Boundary | 0.1894 | 0.1948 | 0.1740 | −0.0155 |
| Multimodal | 0.6131 | 0.5036 | 0.5501 | −0.0630 |
| Noisy | 0.5213 | 0.4588 | 0.5531 | +0.0318 |
| Plateau | 0.3442 | 0.3217 | 0.3706 | +0.0264 |
| Rotated | 0.3169 | 0.2897 | 0.3465 | +0.0296 |
| Smooth | 0.3082 | 0.2627 | 0.3376 | +0.0293 |
| Sparse | 0.1941 | 0.3199 | 0.2634 | +0.0693 |

Across these families, seeded search returned exact corners in 10.8% of its
suggestions, versus 4.8% for dense and 5.3% for general. This suggests testing
the contribution of corner proposals separately. The current comparison also
changes initialization, move generation and the number of walks.

### Held-out confirmation

Job 20377 ran 30 new histories per qualifying family with 100 additional
evaluations. Differences are seeded minus the listed reference. The intervals
use 5,000 paired bootstrap resamples per family. Final regret is the best
evaluated latent loss in original units. The gate uses the upper area bound
against general, which must be below +0.02.

| Family | Reference | Area change | Paired 95% interval | Final regret change | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| Boundary | General | +0.0037 | [−0.0014, +0.0091] | +0.00038 | 10.65× |
| Multimodal | General | +0.0191 | [−0.0090, +0.0464] | +0.00135 | 11.87× |
| Boundary | Dense | −0.0023 | [−0.0094, +0.0041] | +0.00036 | 0.68× |
| Multimodal | Dense | +0.0009 | [−0.0308, +0.0321] | +0.00018 | 0.74× |

Boundary cleared the margin even though its mean final regret was higher.
The multimodal interval allows a larger regression than the margin.
Neither comparison with dense establishes a quality advantage.

Speedup is the reciprocal of the median paired ratio of median suggestion
latencies. Seeded p95 latency was 7.9% and 6.8% of general on boundary and
multimodal respectively. It allocated about 93–94% fewer bytes than general
and about 6% more than dense. JVM execution order affected these timings.
Across the two confirmation families, the median general-to-seeded latency
ratio ranged from 4.8× when seeded ran first to 19.8× when general ran first.
Treat the ratios as end-to-end results for this rotating-order design.

Both jobs ran on Linux ARM64 with JDK 25. An independent trace audit
recomputed latent losses, incumbent updates, normalized areas, checkpoint
regret and work totals for 5,250 screening and 18,000 confirmation suggestions.
Every coordinate was within bounds. No arm repeated a decoded point in the
same study, including the eight initial observations.
