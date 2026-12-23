import json
import unittest

from mixed_results import summarize


class MixedResultsTest(unittest.TestCase):
    request = {"bench": {"request": {"parameters": dict(
        study="mixed", task="sphere", categorical="10", seed="1,2", trials="100")}}}

    def row(self, seed, combo, vizier, final=0.25):
        metrics = []
        for arm, seconds in (("combo", combo), ("vizier", vizier)):
            values = {"gap-25": .5, "gap-100": final, "area-25": .7,
                      "area-100": .4, "seconds": seconds, "repeats": 0}
            metrics.extend(dict(name=f"{arm}.{k}", value=v) for k, v in values.items())
        data = {"caseId": f"mixed/sphere/10/{seed}/100", "metrics": metrics}
        return json.dumps({"status": "DONE", "record": {"labBench": data}})

    def test_require_complete_pairs_and_monotone_incumbents(self):
        a = self.row(1, 1, 10)
        for rows in ([a], [a, a], [a, self.row(2, 1, 10, .6)], [a, self.row(3, 1, 10)]):
            with self.assertRaises(ValueError):
                summarize(self.request, rows)

    def test_speedup_uses_paired_ratios_and_ties_are_not_wins(self):
        rows = [self.row(1, 1, 10), self.row(2, 10, 20)]
        result = summarize(self.request, rows)["sphere/50%"]
        self.assertEqual(6, result["median_speedup"])
        self.assertEqual(0, result["wins-gap-100"])

    def test_recipe_pairs_are_matched_by_case_and_worker(self):
        request = json.loads(json.dumps(self.request))
        request["configs"] = [{"label": "baseline", "param.recipe": "baseline"},
                              {"label": "candidate", "param.recipe": "mixed"}]

        def revision(seed, arm, host, receipt="same"):
            candidate = arm == "candidate"
            row = json.loads(self.row(seed, 1 if candidate else 3, 10, .125 if candidate else .25))
            result = row["record"]["labBench"]
            result["metrics"] = [m for m in result["metrics"] if m["name"].startswith("combo.")]
            row["record"]["labExecution"] = {"receiptSha256": receipt}
            return json.dumps(dict(row, arm=arm, host=host, repeat=0))

        rows = [revision(1, "candidate", "a"), revision(2, "baseline", "b"),
                revision(1, "baseline", "a"), revision(2, "candidate", "b")]
        group = summarize(request, rows)["sphere/50%"]
        self.assertEqual(3, group["median_speedup"])
        self.assertEqual(2, group["wins-gap-100"])
        self.assertEqual((-.125, -.125), group["interval-gap-100"])
        for invalid in [rows[:-1], rows + rows[:1], rows[:-1] + [revision(2, "candidate", "a")],
                        rows[:-1] + [revision(2, "candidate", "b", "replacement")]]:
            with self.assertRaises(ValueError):
                summarize(request, invalid)
