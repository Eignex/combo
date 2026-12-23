#!/usr/bin/env bash
# Run via :combo-bench:smoke with the installed adapter and Gradle's JDK.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
pair=combo-bench/lab/pair.sh
bench=combo-bench/build/install/combo-bench/bin/combo-bench

"$pair" quadratic,noisy main feature gp |
  jq -e '.repeats == 3 and .repeatOrder == "pass" and
    [.configs[].ref] == ["main","feature"] and [.configs[]."param.algorithms"] == ["gp","gp"] and
    .bench.request.parameters == {workloads:"quadratic,noisy"} and
    (has("tags") or has("vcpus") or has("sessionVcpus") | not)' >/dev/null
"$pair" all main feature |
  jq -e '.bench.request.parameters == {} and
    all(.configs[]; ."param.algorithms" == "gp,forest,random")' >/dev/null
if "$pair" noisy,noisy main feature >/dev/null 2>&1; then exit 1; fi
if "$pair" all main feature typo >/dev/null 2>&1; then exit 1; fi
"$pair" bandit main feature |
  jq -e '.bench.request.parameters == {workloads:"bandit"} and
    all(.configs[]; ."param.algorithms" == "linear,online-forest,random")' >/dev/null
if "$pair" delayed main feature gp >/dev/null 2>&1; then exit 1; fi
if "$pair" drift,noisy main feature >/dev/null 2>&1; then exit 1; fi
if "$pair" bandit main feature linear "" >/dev/null 2>&1; then exit 1; fi

# Only the historical campaigns need the archived input.
jq -se '.[0].buildTasks == [":combo-bench:installDist"] and
  (.[0] | .buildTasks += [":combo-bench:prepareDiagnosticFixtures"] |
    .planInputs += ["combo-bench/build/fixtures/gp-fitting-validation.csv.gz"]) == .[1]' \
  combo-bench/lab/bench.json combo-bench/lab/historical.json >/dev/null
jq -se 'all(.[]; (has("vcpus") | not) and
  (if .bench.request.parameters.study == "mixed" then
     (has("sessionVcpus") | not) and .bench.manifest == "combo-bench/lab/vizier.json"
   elif .bench.request.parameters.study == "yahpo" then
     (has("sessionVcpus") | not) and .bench.manifest == "combo-bench/lab/refinement.json"
   else .sessionVcpus == 8 and
     .bench.manifest == (if .bench.request.parameters.phase == "historical"
       then "combo-bench/lab/historical.json" else "combo-bench/lab/bench.json" end)
   end))' \
  combo-bench/lab/campaigns/*.json >/dev/null

out=$(mktemp -d combo-bench/build/smoke.XXXXXX)
# Plan mixed comparisons without downloading the optional Python runtime in CI.
jq '.bench.request' combo-bench/lab/campaigns/search-mixed.json > "$out/mixed.json"
"$bench" plan "$out/mixed.json" | jq -e '
  (.cases | length) == 10 and ([.cases[].id] | unique | length) == 10 and
  all(.cases[]; .resources.cpus == 1 and .parameters.trials == "100" and
    .inputs[0].path == "combo-bench/build/vizier/runtime.tar.gz")' >/dev/null
"$pair" smoke main main gp forest > "$out/pair.json"
jq -e '.repeats == 1 and .bench.manifest == "combo-bench/lab/bench.json" and
  [.configs[]."param.algorithms"] == ["gp","forest"]' "$out/pair.json" >/dev/null
"$bench" describe | jq -e '.id == "combo-bench"' >/dev/null
for arm in baseline candidate; do
  jq --arg arm "$arm" '.bench.request.parameters as $shared | .configs[] | select(.label == $arm) |
    {parameters: ($shared + {algorithms: ."param.algorithms"})}' "$out/pair.json" > "$out/$arm.json"
  "$bench" plan "$out/$arm.json" | jq -e '.cases | select(length == 1) | .[0]' > "$out/$arm-case.json"
  "$bench" run "$out/$arm-case.json" "$out/$arm"
  jq -e --slurpfile request "$out/$arm.json" '
    .status == "success" and .caseId == "quadratic/3/1" and
    any(.metrics[]; .name == ($request[0].parameters.algorithms + ".evaluations") and .value == 4)
  ' "$out/$arm/result.json" >/dev/null
done
"$pair" delayed main main linear online-forest |
  jq '{parameters: (.bench.request.parameters + {seeds:"3",budget:"12",
    algorithms: ([.configs[]."param.algorithms"] | join(","))})}' > "$out/delayed.json"
"$bench" plan "$out/delayed.json" | jq -e '.cases | select(length == 1) | .[0]' > "$out/delayed-case.json"
"$bench" run "$out/delayed-case.json" "$out/delayed"
jq -e '.status == "success" and .caseId == "delayed/3/1" and
  ([.metrics[] | select(.name | endswith(".cumulative-regret")) | .value] | length == 2 and all(.[]; . >= 0))' \
  "$out/delayed/result.json" >/dev/null
echo "Local smoke results in $out"
