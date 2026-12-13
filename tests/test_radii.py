"""Pixel-level checks for the circular crossing and catalogue cuts."""

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np

from pyTwinPeaks import Finder_functions as f


class TestRadii(unittest.TestCase):
    def measure(self, depth, centres=(0.0,), mask=None):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            self.addCleanup(plt.close, "all")
            f.void_radii(
                True,
                tmp,
                depth,
                40.0,
                4,
                np.array(centres),
                np.zeros(len(centres)),
                40,
                2.5,
                2.5,
                survey_mask=mask,
                save_diagnostics=True,
            )
            cat = f.load_void_catalogue(Path(tmp) / "voids_radii.txt")
            return cat, (Path(tmp) / "voids_diagnostics.txt").read_text()

    def test_interpolated_circular_crossing(self):
        y, x = np.indices((40, 40))
        distance = np.hypot(x - 20.5, y - 20.5)
        depth = np.where(distance <= 4.5, 4.0, 0.0)
        # The square enclosing each disc has extra zero-valued corner pixels.
        steps = np.arange(1.5, 14.0, 1.0)
        means = np.array([np.mean(depth[distance <= r]) for r in steps])
        end = np.flatnonzero(means < 2.5)[0]
        expected = np.interp(2.5, means[end - 1 : end + 1][::-1], steps[end - 1 : end + 1][::-1])
        cat, _ = self.measure(depth)
        self.assertEqual(cat.shape, (1, 3))
        self.assertAlmostEqual(cat[0, 2], expected, places=5)

    def test_no_crossing(self):
        cat, log = self.measure(np.full((40, 40), 4.0))
        self.assertEqual(len(cat), 0)
        self.assertIn("maximum_radius_no_crossing", log)

    def test_coverage_and_mask(self):
        depth = np.full((40, 40), 4.0)
        mask = np.ones_like(depth, dtype=bool)
        mask[20, 20] = False
        cat, log = self.measure(depth, mask=mask)
        self.assertEqual(len(cat), 0)
        self.assertIn("invalid_center", log)
        cat, log = self.measure(depth, centres=(-20.0,))
        self.assertEqual(len(cat), 0)
        self.assertIn("edge_coverage_failed", log)

    def test_nearby_candidates(self):
        y, x = np.indices((40, 40))
        cat, log = self.measure(np.where(np.hypot(x - 20.5, y - 20.5) < 6, 4.0, 0.0), centres=(0.0, 1.0))
        self.assertEqual(len(cat), 1)
        self.assertIn("overlap_removed", log)
