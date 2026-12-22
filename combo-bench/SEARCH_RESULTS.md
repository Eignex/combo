# Classic BO search results

Keep general search as the default. Dense multistart met the held-out quality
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

The [covariance replay](SEARCH.md#isolate-gp-covariance-construction) compared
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
3.78e-15 across the tested matrices. These local results cover normalized
inputs and one CPU backend. They leave the crossover dimension, posterior
sensitivity and end-to-end effects open. Combo keeps the direct calculation
in production. The alternative uses existing Koblas operations in the benchmark.
