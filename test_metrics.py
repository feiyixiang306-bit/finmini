import json
import unittest
from decimal import Decimal as D
from pathlib import Path
from metrics import average, display, load, mixture
from predictions import score


class FinMiniTests(unittest.TestCase):
    def setUp(self):
        self.rows = load()
        with Path(__file__).with_name("example.jsonl").open(encoding="utf-8-sig") as f:
            self.example = [json.loads(line) for line in f if line.strip()]

    def test_reported_averages(self):
        self.assertEqual(display(average(self.rows)).split(), ["61.4%", "74.2%", "77.3%"])
        self.assertEqual(display(average(self.rows, True)).split(), ["56.6%", "62.3%", "64.4%"])

    def test_mixture_matches_observed_share(self):
        mix = mixture(self.rows, D(2615) / D(3225))
        for x, y in zip(mix, average(self.rows, True)):
            self.assertLess(abs(x-y), D("1e-20"))

    def test_mixture_endpoints_and_range(self):
        for share, domain in [(0, "sentiment"), (1, "direction")]:
            self.assertEqual(mixture(self.rows, share),
                             average([r for r in self.rows if r.domain == domain], True))
        with self.assertRaises(ValueError):
            mixture(self.rows, 2)

    def test_invalid_answer_stays_in_denominator(self):
        data = score(self.example)
        self.assertEqual(data["tasks"]["SM-CIKM"]["invalid"], 1)
        self.assertEqual((data["macro"], data["pooled"]), (0.625, 0.6))

    def test_ids_and_labels(self):
        for rows in [[], self.example * 2, [dict(self.example[0], target="up")]]:
            with self.assertRaises(ValueError):
                score(rows)


if __name__ == "__main__":
    unittest.main()
