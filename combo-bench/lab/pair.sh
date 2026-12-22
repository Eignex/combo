#!/usr/bin/env bash
# Print a request for inspection. Only the lab client submits it.
set -euo pipefail

if (( $# < 3 || $# > 5 )); then
  echo "usage: pair.sh WORKLOADS BASE_REF CANDIDATE_REF [BASE_ALGORITHMS [CANDIDATE_ALGORITHMS]]" >&2
  exit 2
fi
jq -n --arg workloads "${1:?}" --arg a "${2:?}" --arg b "${3:?}" \
  --arg am "${4-}" --arg bm "${5-}" '
  def selection($allowed):
    split(",") as $items |
    if ($items - $allowed == []) and ($items | unique | length) == ($items | length)
    then . else error("Unknown or duplicate selection: \(.)") end;
  ["changing-load", "delayed", "drift", "nonlinear"] as $contexts |
  ($workloads == "bandit" or ($contexts | index($workloads | split(",")[0]) != null)) as $bandit |
  (if $bandit then ["linear", "online-forest", "random"] else ["gp", "forest", "random"] end) as $defaults |
  ($defaults + (if $bandit then ["linear-low", "linear-tight", "linear-shrink", "forest-small", "forest-wide", "forest-early"] else [] end)) as $allowed |
  (if $am == "" then $defaults | join(",") else $am | selection($allowed) end) as $base |
  {
    name: "combo-ab", repository: "Eignex/combo",
    description: "Compare optimization regret at equal evaluation budgets.",
    repeats: (if $workloads == "smoke" then 1 else 3 end), repeatOrder: "pass",
    configs: [{label: "baseline", ref: $a, "param.algorithms": $base},
              {label: "candidate", ref: $b, "param.algorithms": (if $bm == "" then $base else $bm | selection($allowed) end)}],
    bench: {manifest: "combo-bench/lab/bench.json", request: {parameters:
      (if $workloads == "smoke" then {smoke: "true"}
       elif $workloads == "all" then {}
       elif $workloads == "bandit" then {workloads: "bandit"}
       elif $bandit then {workloads: ($workloads | selection($contexts))}
       else {workloads: ($workloads | selection(["quadratic", "multimodal", "logarithmic", "noisy", "conditional"]))} end)
    }}
  }'
