# Classic BO search experiments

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
