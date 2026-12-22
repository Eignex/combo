#!/usr/bin/env bash
# Print a request for inspection. Only the lab client submits it.
set -euo pipefail

if (( $# < 3 || $# > 5 )); then
  echo "usage: pair.sh WORKLOADS BASE_REF CANDIDATE_REF [BASE_ALGORITHMS [CANDIDATE_ALGORITHMS]]" >&2
  exit 2
fi
baseline=${4-gp,forest,random}
candidate=${5-$baseline}

jq -n --arg workloads "${1:?}" --arg a "${2:?}" --arg b "${3:?}" \
  --arg am "${baseline:?}" --arg bm "${candidate:?}" '
  def selection($allowed):
    split(",") as $items |
    if ($items - $allowed == []) and ($items | unique | length) == ($items | length)
    then . else error("Unknown or duplicate selection: \(.)") end;
  def algorithms: selection(["gp", "forest", "random"]);
  {
    name: "combo-ab", repository: "Eignex/combo", vcpus: 1,
    description: "Compare optimization regret at equal evaluation budgets.",
    repeats: (if $workloads == "smoke" then 1 else 3 end), repeatOrder: "pass",
    configs: [{label: "baseline", ref: $a, "param.algorithms": ($am | algorithms)},
              {label: "candidate", ref: $b, "param.algorithms": ($bm | algorithms)}],
    bench: {manifest: "combo-bench/lab/bench.json", request: {parameters:
      (if $workloads == "smoke" then {smoke: "true"}
       elif $workloads == "all" then {}
       else {workloads: ($workloads | selection(["quadratic", "multimodal", "logarithmic", "noisy", "conditional"]))} end)
    }}
  }'
