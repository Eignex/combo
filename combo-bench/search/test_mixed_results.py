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
