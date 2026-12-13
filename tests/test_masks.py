import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pyTwinPeaks import Finder_functions as f


class TestMask(unittest.TestCase):
    def test_masked_mean(self):
        data = np.full((60, 80), 4.0)
        mask = np.ones_like(data, dtype=bool)
        mask[28:34, 30:36] = False
        data[~mask] = 1e6
        smoothed, valid, support = f.masked_gaussian_smooth(data, 2.0, mask, minimum_support=0.8)
        np.testing.assert_allclose(smoothed[valid], 4.0)
        self.assertFalse(valid[30, 32])
        self.assertTrue(np.isnan(smoothed[30, 32]))
        self.assertTrue(np.all(support[valid] >= 0.8))

    def test_nonfinite_pixels(self):
        image = np.array([[0.0, np.nan], [4.0, 3.0]])
        mask = np.array([[1, 1], [0, 1]], dtype=bool)
        np.testing.assert_array_equal(f.normalise_survey_mask(image, mask), [[1, 0], [0, 1]])
        with self.assertRaises(ValueError):
            f.normalise_survey_mask(image, mask[:1])

    def test_masked_run_omits_uncorrected_spectrum(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp) / "field.fits"
            raw = np.zeros((100, 100))
            raw[:, :10] = np.nan
            f.write_map(path, raw, 30 / 60, 1.0)
            with self.assertRaises(ValueError):
                f.run_map(path, tmp)
            out = f.run_map(
                path, tmp, survey_mask=np.isfinite(raw), config=f.FinderConfig(save_pdfs=False)
            )
            self.assertTrue((out / "txt_map/PDF.txt").exists())
            self.assertFalse((out / "txt_map/Pl.txt").exists())
