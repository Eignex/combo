import json
import unittest

from analyze import read_rows, summarize


def campaign(n=10, reps=1, budget=25):
    params = dict(workloads="smooth", dimensions="8", phase="loop", budget=str(budget),
                  repetitions=str(reps), seeds=",".join(map(str, range(n))), arms="general,multistart")
    return {"bench": {"request": {"parameters": params}}}


def row(seed, rep=1, delta=0, budget=25):
    metrics = []
    for arm, area, latency in (("general", 0.3, 10), ("multistart", 0.3 + delta, 1)):
        values = {"area": area, "regret": 0.1, "median-ms": latency, "p95-ms": latency,
                  "bytes-per-call": 10 * latency}
        for checkpoint in (25, 50, 100):
            if budget >= checkpoint:
                values[f"regret-{checkpoint}"] = 0.1
        metrics.extend(dict(name=f"{arm}.{name}", value=value) for name, value in values.items())
    data = {"caseId": f"search/loop/smooth/gp-ei/d8/n8/{seed}/{rep}", "metrics": metrics}
    return json.dumps({"status": "DONE", "record": {"labBench": data}})


class AnalysisTest(unittest.TestCase):
    def test_incomplete_or_unmatched_pairs_are_rejected(self):
        for rows in ([row(0)], [row(0), row(0)], [row(0), row(2)], [row(0), '{"status":"FAILED"}']):
            with self.assertRaises(ValueError):
                read_rows(campaign(2), rows)
        missing = json.loads(row(0))
        data = missing["record"]["labBench"]
        data["metrics"] = [m for m in data["metrics"] if m["name"].startswith("general.")]
        with self.assertRaises(ValueError):
            read_rows(campaign(1), [json.dumps(missing)])

    def test_pair_repetitions_do_not_inflate_seed_count(self):
        result = summarize(campaign(5, 2), [row(s, r, r * 0.01) for s in range(5) for r in (1, 2)])
        stats = result["groups"]["smooth/d8"]["multistart"]
        self.assertEqual(stats["seeds"], 5)
        self.assertAlmostEqual(stats["mean_delta"], 0.015)
        self.assertEqual(result["qualifying"], [])

    def test_seeded_candidate_is_fixed_even_when_multistart_wins(self):
        request = campaign(10)
        request["name"] = "combo-search-seeded-screen"
        request["bench"]["request"]["parameters"]["arms"] += ",seeded"
        rows = []
        for seed in range(10):
            data = json.loads(row(seed, delta=-0.05))
            metrics = data["record"]["labBench"]["metrics"]
            metrics.extend([dict(m, name=m["name"].replace("general.", "seeded."))
                            for m in metrics if m["name"].startswith("general.")])
            rows.append(json.dumps(data))
        result = summarize(request, rows)
        self.assertEqual(result["candidate"], "seeded")
        self.assertEqual(result["qualifying"], ["smooth/d8"])
        self.assertAlmostEqual(result["vs_multistart"]["smooth/d8"]["seeded"]["mean_delta"], 0.05)

    def test_confirmation_requires_upper_bound(self):
        passed = summarize(campaign(30, budget=100), [row(s, delta=0.01, budget=100) for s in range(30)])
        self.assertEqual(passed["confirmed"], ["smooth/d8"])
        varied = [row(s, delta=0.15 if s % 2 else -0.15, budget=100) for s in range(30)]
        result = summarize(campaign(30, budget=100), varied)
        self.assertEqual(result["qualifying"], ["smooth/d8"])
        self.assertEqual(result["confirmed"], [])


if __name__ == "__main__":
    unittest.main()
