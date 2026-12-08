import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiment import (
    adaptive_interval_scores,
    calibration_curve,
    conformal_radius,
    interval_scores,
    local_roughness,
    run,
    scores,
)
from model import ResidualCNN
from terrain import interpolate, make_examples, observation_mask, rasterize, read_autzen, spatial_split


class TerrainTests(unittest.TestCase):
    def test_raster_uses_highest_return_and_preserves_holes(self):
        points = np.array([[8, 9, 2], [8.2, 9, 6], [12.1, 9, 5]])
        np.testing.assert_equal(rasterize(points), [[6, np.nan, 5]])

    def test_disjoint_spatial_strips(self):
        grid = np.tile(np.arange(20), (5, 1))
        strips = spatial_split(grid)
        self.assertEqual([strip.shape[1] for strip in strips], [12, 2, 2, 4])
        self.assertLess(strips[0].max(), strips[1].min())
        self.assertLess(strips[1].max(), strips[2].min())
        self.assertLess(strips[2].max(), strips[3].min())

    def test_masks_are_reproducible_and_hide_only_measured_cells(self):
        grid = np.arange(30.0).reshape(5, 6)
        grid[1, 1] = np.nan
        mask = observation_mask(grid, 41)
        np.testing.assert_equal(mask, observation_mask(grid, 41))
        self.assertFalse(mask[1, 1])
        self.assertEqual(mask.sum(), round(29 * 0.4))

    def test_one_cell_tiles_preserve_seeded_point_sampling(self):
        grid = np.arange(35.0).reshape(5, 7)
        grid[0, 3] = np.nan
        measured = np.flatnonzero(np.isfinite(grid))
        expected = np.zeros_like(grid, dtype=bool)
        chosen = np.random.default_rng(23).choice(measured, 14, replace=False)
        expected.flat[chosen] = True
        np.testing.assert_equal(observation_mask(grid, 23, block_cells=1), expected)

    def test_tile_mask_matches_budget_with_holes_and_partial_edge_tiles(self):
        grid = np.arange(80.0).reshape(8, 10)
        grid[1, 2:6] = np.nan
        grid[6:, :3] = np.nan
        measured = np.isfinite(grid)
        mask = observation_mask(grid, 23, block_cells=3)
        self.assertEqual(mask.sum(), round(measured.sum() * 0.4))
        self.assertFalse(np.any(mask & ~measured))
        np.testing.assert_equal(mask, observation_mask(-grid, 23, block_cells=3))
        self.assertFalse(np.array_equal(mask, observation_mask(grid, 19, block_cells=3)))

        mixed = full = empty = 0
        for row in range(0, grid.shape[0], 3):
            for col in range(0, grid.shape[1], 3):
                tile = np.s_[row:row + 3, col:col + 3]
                tile_mask = mask[tile][measured[tile]]
                if tile_mask.size:
                    full += int(tile_mask.all())
                    empty += int(not tile_mask.any())
                    mixed += int(tile_mask.any() and not tile_mask.all())
        self.assertGreater(full, 0)
        self.assertGreater(empty, 0)
        self.assertLessEqual(mixed, 1)

    def test_tile_mask_handles_single_tile_and_validates_side(self):
        grid = np.array([[2.0, np.nan, 3.0]])
        for keep in (0.01, 0.99):
            self.assertEqual(observation_mask(grid, 0, keep, block_cells=5).sum(), 1)
        for side in (0, -2, 1.5):
            with self.subTest(side=side), self.assertRaises(ValueError):
                observation_mask(grid, 0, block_cells=side)

    def test_idw_keeps_observations_and_handles_few_neighbors(self):
        sparse = np.array([[2.0, np.nan, 6.0]])
        np.testing.assert_allclose(interpolate(sparse), [[2, 4, 6]])
        np.testing.assert_equal(interpolate(np.array([[np.nan, 8.0]])), [[8, 8]])

    def test_hidden_heights_cannot_change_model_inputs(self):
        grid = np.arange(56.0).reshape(7, 8)
        observed = observation_mask(grid, 12)
        before = make_examples(grid, observed)
        after = make_examples(np.where(observed, grid, grid + 200), observed)
        np.testing.assert_equal(before.patches, after.patches)
        np.testing.assert_equal(before.baseline, after.baseline)
        np.testing.assert_allclose(after.target, before.target + 200)

    def test_constant_vertical_shift_is_preserved(self):
        grid = np.arange(56.0).reshape(7, 8)
        observed = observation_mask(grid, 4)
        before = make_examples(grid, observed)
        after = make_examples(grid + 250, observed)
        np.testing.assert_allclose(after.patches, before.patches, atol=1e-6)
        np.testing.assert_allclose(after.baseline, before.baseline + 250)

    def test_rejects_a_corrupt_local_fixture(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "autzen_trim.las"
            path.write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                read_autzen(path)
            self.assertEqual(path.read_bytes(), b"truncated")


class NetworkTests(unittest.TestCase):
    def test_block_experiment_changes_test_errors_with_fixed_calibration(self):
        y, x = np.indices((14, 50))
        xyz = np.column_stack((2 * x.ravel(), 2 * y.ravel(), (x % 5 + y % 3).ravel()))
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("experiment.read_autzen", return_value=xyz),
        ):
            root = Path(directory)
            points = run(root / "synthetic.las", root / "points", 1, 17)
            blocks = run(root / "synthetic.las", root / "blocks", 1, 17, test_block_cells=3)
        self.assertNotIn("test_mask_block_cells", points)
        self.assertEqual(blocks["test_mask_block_cells"], 3)
        for field in ("selected_epoch", "validation_cnn_mae_m", "conformal_interval"):
            self.assertEqual(points[field], blocks[field])
        self.assertEqual(points["adaptive_conformal_interval"]["normalized_score_quantile"],
                         blocks["adaptive_conformal_interval"]["normalized_score_quantile"])
        for point_mask, block_mask in zip(points["test_masks"], blocks["test_masks"]):
            self.assertEqual(point_mask["seed"], block_mask["seed"])
            self.assertEqual(point_mask["hidden_cells"], block_mask["hidden_cells"])
        self.assertNotEqual(points["test"]["cnn"]["mae_m"], blocks["test"]["cnn"]["mae_m"])

    def test_conformal_radius_uses_finite_sample_correction(self):
        errors = np.arange(1.0, 10.0)
        self.assertEqual(conformal_radius(errors, confidence=0.8), 8.0)
        self.assertEqual(
            interval_scores(np.array([-8.0, 8.1]), radius=8.0),
            {"coverage": 0.5, "mean_width_m": 16.0},
        )

    def test_conformal_radius_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            conformal_radius([])
        with self.assertRaises(ValueError):
            conformal_radius([1.0, np.nan])
        with self.assertRaises(ValueError):
            conformal_radius([1.0], confidence=1.0)

    def test_calibration_curve_reports_coverage_and_monotone_width(self):
        curve = calibration_curve(
            np.arange(1.0, 10.0),
            np.array([0.5, 2.5, 8.5]),
            confidences=(0.5, 0.8),
        )
        self.assertEqual(
            [point["target_coverage"] for point in curve], [0.5, 0.8]
        )
        np.testing.assert_allclose(
            [point["coverage"] for point in curve], [2 / 3, 2 / 3]
        )
        self.assertEqual([point["radius_m"] for point in curve], [5.0, 8.0])
        self.assertLess(curve[0]["mean_width_m"], curve[1]["mean_width_m"])

    def test_local_roughness_has_floor_and_uses_relief_channel(self):
        patches = np.zeros((2, 5, 5, 2), dtype=np.float32)
        patches[1, ..., 0] = np.arange(25).reshape(5, 5) / 5.0
        scales = local_roughness(patches)
        self.assertEqual(scales[0], 0.25)
        self.assertGreater(scales[1], scales[0])
        patches[1, ..., 1] = 1
        np.testing.assert_equal(local_roughness(patches), scales)

    def test_adaptive_interval_scores_use_per_example_widths(self):
        result = adaptive_interval_scores(
            errors=np.array([0.2, 2.0]),
            scales=np.array([0.25, 2.0]),
            multiplier=1.0,
        )
        self.assertEqual(result, {"coverage": 1.0, "mean_width_m": 2.25})
        with self.assertRaises(ValueError):
            adaptive_interval_scores([1.0], [1.0, 2.0], 1.0)

    def test_gradients_of_both_convolutions_and_head(self):
        rng = np.random.default_rng(42)
        model = ResidualCNN()
        model.weights = [w.astype(np.float64) for w in model.weights]
        model.weights[-2][:] = rng.normal(0, 0.2, len(model.weights[-2]))
        patches = rng.normal(size=(4, 5, 5, 2))
        derivative = rng.normal(size=4)
        _, cache = model.forward(patches)
        gradients = model.backward(cache, derivative)
        for weight, gradient in zip(model.weights, gradients):
            direction = rng.normal(size=weight.shape)
            eps = 1e-6
            weight += eps * direction
            plus = model.forward(patches)[0] @ derivative
            weight -= 2 * eps * direction
            minus = model.forward(patches)[0] @ derivative
            weight += eps * direction
            self.assertAlmostEqual((plus - minus) / (2 * eps), (gradient * direction).sum(), places=6)

    def test_training_can_learn_a_residual(self):
        rng = np.random.default_rng(19)
        model = ResidualCNN()
        patches = rng.normal(size=(20, 5, 5, 2)).astype(np.float32)
        np.testing.assert_equal(model.predict(patches), np.zeros(20))
        target = np.full(20, 0.5, np.float32)
        for _ in range(50):
            model.train_batch(patches, target)
        self.assertLess(scores(model.predict(patches) - target)["mae_m"], 0.1)


if __name__ == "__main__":
    unittest.main()
