import json
import unittest

from mask_report import DEFAULT, compare, report


class MaskReportTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(DEFAULT.read_text(encoding="utf-8"))

    def test_reference_report(self):
        output = report(self.data)
        self.assertIn("| blocks | 200027 | 0.98 | 35.00 |", output)
        self.assertIn("| random | 20 | 20 | 19 | 17 |", output)
        self.assertEqual(output, DEFAULT.with_name("mask_report.md").read_text(encoding="utf-8"))

    def test_ties_do_not_count(self):
        for row in self.data["random"]["masks"]:
            row["cnn"] = row["idw"]
        self.assertIn("| random | 20 | 0 | 0 | 0 |", report(self.data))

    def test_duplicate_mask(self):
        rows = self.data["blocks"]["masks"]
        rows[1] = rows[0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            list(compare(self.data))

    def test_different_budget(self):
        self.data["bands"]["masks"][0]["hidden_cells"] += 1
        with self.assertRaisesRegex(ValueError, "hidden cell"):
            report(self.data)

    def test_invalid_metric(self):
        self.data["random"]["masks"][0]["cnn"]["mae_m"] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid mae"):
            report(self.data)
