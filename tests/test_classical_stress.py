import unittest
import numpy as np

from evaluation.classical_stress import local_affine, per_mask, summarize


class ClassicalStressTests(unittest.TestCase):
    def test_exact_plane_and_preservation(self):
        y, x = np.indices((12, 12))
        z = 2.5 * x - 1.2 * y + 100
        observed = (x+y) % 4 == 0
        p = local_affine(np.where(observed, z, np.nan))
        np.testing.assert_allclose(p, z, atol=1e-10)
        np.testing.assert_array_equal(p[observed], z[observed])

    def test_rank_deficient_and_one_observation(self):
        z = np.full((4, 5), np.nan)
        z[0, :3] = 8
        np.testing.assert_allclose(local_affine(z), 8)
        z[0, :2] = np.nan
        np.testing.assert_allclose(local_affine(z), 8)

    def test_vertical_offset(self):
        z = np.arange(25.).reshape(5, 5)
        z[1:4, 1:4] = np.nan
        np.testing.assert_allclose(local_affine(z + 100) - 100, local_affine(z))

    def test_scores_exclude_natural_holes_and_match_methods(self):
        z = np.arange(36.).reshape(6, 6)
        z[1, 1] = np.nan
        o = np.isfinite(z) & (z % 3 == 0)
        rows = per_mask(z, o)
        full = [r for r in rows if r['distance_min_cells'] == 0]
        self.assertEqual(len(full), 5)
        self.assertEqual({r['n'] for r in full}, {int((np.isfinite(z) & ~o).sum())})
        for r in full:
            self.assertEqual(sum(b['n'] for b in rows if b['method'] == r['method']
                                 and b['distance_min_cells'] > 0), r['n'])

    def test_equal_terrain_weight_not_equal_pixel_weight(self):
        base = dict(kind='hills', pattern='holes', keep=.4, distance_min_cells=0,
                    distance_max_cells=None, method='idw')
        rows = [dict(base, site=0, n=10, mae_m=1., rmse_m=1.),
                dict(base, site=1, n=100, mae_m=3., rmse_m=3.)]
        self.assertEqual(summarize(rows)[0]['mean_terrain_mae_m'], 2.)


if __name__ == '__main__':
    unittest.main()
