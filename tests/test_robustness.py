import unittest

import numpy as np

from robustness import PATTERNS, evaluate, mask, summarize
from terrain import make_examples, observation_mask


class ZeroCorrection:
    def predict(self, patches):
        return np.zeros(len(patches))


class RobustnessTests(unittest.TestCase):
    def setUp(self):
        self.surface = np.arange(600, dtype=float).reshape(30, 20)
        self.surface[::3, ::2] = np.nan

    def test_budget_and_reproducibility(self):
        reference = observation_mask(self.surface, 12)
        np.testing.assert_array_equal(reference, mask(self.surface, 12, "random"))
        for pattern in PATTERNS:
            observed = mask(self.surface, 12, pattern)
            self.assertEqual(observed.sum(), reference.sum())
            self.assertTrue(np.isfinite(self.surface[observed]).all())
            np.testing.assert_array_equal(observed, mask(self.surface, 12, pattern))

    def test_hidden_heights_do_not_change_inputs(self):
        for pattern in PATTERNS:
            observed = mask(self.surface, 32, pattern)
            changed = self.surface.copy()
            changed[~observed] += 100
            a = make_examples(self.surface, observed)
            b = make_examples(changed, observed)
            np.testing.assert_array_equal(a.patches, b.patches)
            np.testing.assert_array_equal(a.baseline, b.baseline)

    def test_zero_correction_ties_are_not_wins(self):
        for pattern in PATTERNS:
            result = evaluate(ZeroCorrection(), self.surface, pattern, [1, 2])
            self.assertEqual(result["cnn_mae_wins"], 0)
            pooled = result["pooled"]
            self.assertEqual(pooled["hidden_cells"], 600)
            self.assertEqual(pooled["cnn"], pooled["idw"])

    def test_reduction_sign_and_zero_denominator(self):
        ones = np.ones(3)
        self.assertEqual(summarize(ones, ones * 2, ones)["mae_reduction_pct"], -100)
        self.assertIsNone(summarize(ones * 0, ones, ones)["mae_reduction_pct"])
