import unittest

import numpy as np
import torch

from local_mixture import METHODS, blend, example, summary
from geocomplete.data import mask_surface


class MixtureTests(unittest.TestCase):
    def test_hidden_values_do_not_change_inputs(self):
        z = np.arange(256, dtype=np.float32).reshape(16, 16)
        obs = mask_surface(z, .4, "holes", 123)
        before = example(z, "holes", 123, "cpu")
        z[~obs] += 30
        after = example(z, "holes", 123, "cpu")
        for i in [0, 2, 3]:
            torch.testing.assert_close(before[i], after[i])
        self.assertFalse(torch.equal(before[1], after[1]))

    def test_convexity_and_observations(self):
        p = torch.randn(1, 3, 10, 10)
        p[:, :, 0] = 4
        for shape in [(1, 3, 1, 1), p.shape]:
            q = blend(p, torch.randn(shape))
            self.assertTrue((q >= p.amin(1)-1e-6).all())
            self.assertTrue((q <= p.amax(1)+1e-6).all())
            torch.testing.assert_close(q[:, 0], torch.full((1, 10), 4.))

    def test_region_weighting(self):
        rows = [dict(region=r, n=n, pattern=k, mae_m=dict.fromkeys(METHODS, a))
                for k in ("holes", "stripes", "random")
                for r, n, a in [("A", 3, 1), ("A", 1, 5), ("B", 8, 4)]]
        self.assertEqual(summary(rows)["holes"]["local"], 3.0)
