import tempfile
import unittest
from pathlib import Path

import numpy as np

from geocomplete.gap_analysis import analyze_arrays, analyze_file


class GapAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.truth = np.arange(64, dtype=float).reshape(8, 8)
        self.observed = np.ones((8, 8), dtype=bool)
        self.observed[1:3, 1:3] = False
        self.observed[5:7, 5:7] = False
        self.idw = self.truth.copy()
        self.idw[~self.observed] += 2
        self.rbf = self.truth.copy()
        self.rbf[~self.observed] += 1

    def test_components_and_matched_method_comparison(self):
        summary, gaps, bands = analyze_arrays({
            "truth": self.truth, "observed": self.observed,
            "idw": self.idw, "rbf": self.rbf,
        })
        self.assertEqual(summary["connected_gap_components"], 2)
        self.assertEqual(summary["hidden_cells"], 8)
        self.assertEqual(len(gaps), 4)
        self.assertEqual({row["method"] for row in gaps}, {"idw", "rbf"})
        self.assertTrue(all(row["mae_m"] == 2 for row in gaps if row["method"] == "idw"))
        self.assertTrue(all(row["mae_m"] == 1 for row in gaps if row["method"] == "rbf"))
        self.assertTrue(bands)

    def test_rejects_missing_observations_and_bad_predictions(self):
        with self.assertRaises(ValueError):
            analyze_arrays({"truth": self.truth, "observed": np.zeros_like(self.observed),
                            "idw": self.idw})
        broken = self.idw.copy()
        broken[1, 1] = np.nan
        with self.assertRaises(ValueError):
            analyze_arrays({"truth": self.truth, "observed": self.observed, "idw": broken})

    def test_file_export(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "prediction.npz"
            output = Path(directory) / "analysis"
            np.savez(source, truth=self.truth, observed=self.observed,
                     idw=self.idw, rbf=self.rbf)
            analyze_file(source, output)
            self.assertTrue((output / "gap-summary.json").exists())
            self.assertTrue((output / "gap-components.csv").exists())
            self.assertTrue((output / "distance-bands.csv").exists())


if __name__ == "__main__":
    unittest.main()
