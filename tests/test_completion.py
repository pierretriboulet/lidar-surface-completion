import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiment import resolve_device, scores, train
from model import ResidualCNN
from terrain import interpolate, make_examples, observation_mask, rasterize, read_autzen, spatial_split


class TerrainTests(unittest.TestCase):
    def test_raster_uses_highest_return_and_preserves_holes(self):
        points = np.array([[8, 9, 2], [8.2, 9, 6], [12.1, 9, 5]])
        np.testing.assert_equal(rasterize(points), [[6, np.nan, 5]])

    def test_disjoint_spatial_strips(self):
        grid = np.tile(np.arange(20), (5, 1))
        strips = spatial_split(grid)
        self.assertEqual([strip.shape[1] for strip in strips], [12, 4, 4])
        self.assertLess(strips[0].max(), strips[1].min())
        self.assertLess(strips[1].max(), strips[2].min())

    def test_masks_are_reproducible_and_hide_only_measured_cells(self):
        grid = np.arange(30.0).reshape(5, 6)
        grid[1, 1] = np.nan
        mask = observation_mask(grid, 41)
        np.testing.assert_equal(mask, observation_mask(grid, 41))
        self.assertFalse(mask[1, 1])
        self.assertEqual(mask.sum(), round(29 * 0.4))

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
    def test_model_starts_as_exact_idw_correction(self):
        model = ResidualCNN()
        patches = torch.randn(4, 2, 5, 5)
        prediction = model(patches)
        self.assertEqual(tuple(prediction.shape), (4,))
        torch.testing.assert_close(prediction, torch.zeros(4))

    def test_two_convolutions_receive_gradients(self):
        model = ResidualCNN()
        patches = torch.randn(4, 2, 5, 5)
        prediction = model(patches)
        loss = (prediction - 0.3).square().mean()
        loss.backward()
        conv_layers = [layer for layer in model.modules() if isinstance(layer, torch.nn.Conv2d)]
        self.assertEqual(len(conv_layers), 2)
        for layer in conv_layers:
            self.assertIsNotNone(layer.weight.grad)
            self.assertTrue(torch.isfinite(layer.weight.grad).all())

    def test_training_can_learn_a_residual(self):
        torch.manual_seed(19)
        model = ResidualCNN()
        patches = torch.randn(20, 2, 5, 5)
        target = torch.full((20,), 0.5)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(60):
            optimizer.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(model(patches), target)
            loss.backward()
            optimizer.step()
        self.assertLess(scores((model(patches) - target).detach().numpy())["mae_m"], 0.1)

    def test_device_auto_and_cpu(self):
        self.assertEqual(resolve_device("cpu").type, "cpu")
        self.assertIn(resolve_device("auto").type, ("cpu", "cuda", "mps"))

    def test_training_loop_runs_on_cpu(self):
        y, x = np.mgrid[:24, :24]
        surface = (0.12 * x + 0.07 * y + 0.8 * np.sin(x / 4)).astype(float)
        training, validation = surface[:, :14], surface[:, 14:19]
        model, selected_epoch, validation_mae = train(
            training, validation, epochs=2, seed=17,
            device=resolve_device("cpu"), batch_size=64
        )
        self.assertIsInstance(model, ResidualCNN)
        self.assertGreaterEqual(selected_epoch, 0)
        self.assertTrue(np.isfinite(validation_mae))


if __name__ == "__main__":
    unittest.main()
