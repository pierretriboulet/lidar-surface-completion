import unittest

import numpy as np

from geocomplete.paired import paired_bands, regional_scores


class PairedTest(unittest.TestCase):
    def test_distance_edges_and_missing_reference(self):
        z = np.array([[0., 0., 0., np.nan, 0.]])
        rows = paired_bands(z, np.array([[1, 0, 0, 0, 0]]),
                            z + 2, z + 1)
        self.assertEqual([(r["min_cells"], r["pixels"]) for r in rows],
                         [(1, 1), (2, 1), (4, 1)])
        self.assertEqual(rows[-1]["rbf_sum"], 2)

    def test_repeats_and_region_weights(self):
        def row(site, n, error):
            return dict(tile=site + ":0:0", pattern="holes", keep=.4,
                        min_cells=1, max_cells=2, pixels=n,
                        rbf_sum=2*n, network_sum=error*n)
        report = dict(site_regions={"a": "east", "b": "west"},
                      paired_bands=[row("a", 3, 0), row("a", 1, 4), row("b", 9, 3)])
        scores = list(regional_scores(report))
        self.assertEqual([r["gain_m"] for r in scores], [1, -1])

    def test_invalid_predictions_fail(self):
        z = np.zeros(2)
        with self.assertRaises(ValueError):
            paired_bands(z, [True, False], z, np.array([0., np.nan]))
