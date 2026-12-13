"""Configuration, catalogue I/O, and optional full-field regression."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pyTwinPeaks import Finder_functions as f


FITS = Path(__file__).resolve().parents[1] / "data/LCDM/00/2_kappaBApp.fits"


class TestFinder(unittest.TestCase):
    def test_streams(self):
        direct = f.FinderConfig()
        self.assertEqual(f.effective_seed(direct, "00", 1), 1234)
        self.assertEqual(f.bootstrap_seed_from_noise_seed(1234), 1821758205)
        batch = replace(direct, noise_seed_strategy="derived")
        self.assertEqual(f.effective_seed(batch, "00", 1), 2093418128)
        self.assertEqual(f.bootstrap_seed_from_noise_seed(2093418128), 1112721321)
        seeds = {f.effective_seed(batch, lc, slot) for lc in range(256) for slot in range(3)}
        self.assertEqual(len(seeds), 768)
        with self.assertRaises(ValueError):
            f.run_batch("data", config=direct)

    def test_bad_configuration(self):
        for changes in (
            dict(n_seed=-1),
            dict(n_gal=0),
            dict(radius_bin_edges=(1, 2, 2)),
            dict(stop_th=4),
            dict(profile_shells=36),
            dict(minimum_mask_coverage=1.1),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                f.FinderConfig(**changes)

    def test_rectangular_fits(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "field.fits"
            data = np.ones((12, 18), dtype=float)
            f.write_map(source, data, (0.2, 0.6), 1.1)
            k, zs, shape, scale, fov = f.read_map(source, print_summary=False)
            np.testing.assert_array_equal(k, data)
            self.assertEqual((zs, shape), (1.1, (12, 18)))
            np.testing.assert_allclose(scale, (1.0, 2.0))
            np.testing.assert_allclose(fov, (12.0, 36.0))

    def test_matching_and_empty_table(self):
        with TemporaryDirectory() as tmp:
            cat = Path(tmp) / "catalogue.txt"
            cat.write_text("x y r\n")
            self.assertEqual(f.load_void_catalogue(cat).shape, (0, 3))
            cat.write_text("x y r\n0 0 3\n")
            res = f.compare_void_catalogues(cat, cat, tmp, save_results=False)
            self.assertEqual(res["completeness"], 1.0)
            self.assertEqual(res["purity"], 1.0)
            self.assertEqual(f.circular_iou(0, 0, 1, 3, 0, 1), 0.0)
            self.assertAlmostEqual(f.circular_iou(0, 0, 1, 0, 0, 2), 0.25)

    def test_empty_map_and_safe_resume(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            image = Path(tmp) / "empty.fits"
            f.write_map(image, np.zeros((100, 100)), 5 / 60, 0.5)
            cfg = f.FinderConfig(save_pdfs=False, smooth_arcmin=2.5)
            path = f.run_map(image, tmp, config=cfg)
            self.assertEqual(json.loads((path / "run_config.json").read_text())["counts"]["tunnels"], 0)
            self.assertEqual(f.run_map(image, tmp, config=cfg), path)
            with self.assertRaises(FileExistsError):
                f.run_map(image, tmp, config=replace(cfg, minimum_edge_coverage=0.80))
            (path / "txt_map/PDF.txt").write_text("modified")
            with self.assertRaises(FileExistsError):
                f.run_map(image, tmp, config=cfg)
            self.assertEqual((path / "txt_map/PDF.txt").read_text(), "modified")

    @unittest.skipUnless(os.getenv("PYTWINPEAKS_FULL") == "1", "Set PYTWINPEAKS_FULL=1 for LC00.")
    def test_lc00(self):
        with TemporaryDirectory() as root:
            for strategy, expected, reference in (
                ("direct", (86, 79, 79), [1.015625, -0.0068553]),
                ("derived", (95, 75, 74), None),
            ):
                cfg = f.FinderConfig(noise_seed_strategy=strategy)
                out = f.run_map(FITS, root, config=cfg)
                self.assertEqual(f.run_map(FITS, root, config=cfg), out)
                record = json.loads((out / "run_config.json").read_text())
                counts = record["counts"]
                self.assertEqual(
                    tuple(counts[k] for k in ("candidates", "tunnels", "profiles")), expected
                )
                self.assertEqual(len(list(out.glob("*.pdf"))), 8)
                self.assertEqual(len(list(out.glob("voids_*/void_*.txt"))), expected[2])
                self.assertEqual(
                    len(f.load_void_catalogue(out / "txt_map/voids_radii.txt")), expected[1]
                )
                vsf = np.loadtxt(out / "txt_map/VSF.txt")
                self.assertEqual(vsf.shape, (40, 3))
                self.assertEqual(vsf[:, 1].sum(), expected[1])
                stack = np.loadtxt(out / "txt_map/map_00_mean_shear.dat", skiprows=1)
                self.assertEqual(stack.shape, (32, 11))
                if reference:
                    np.testing.assert_allclose(
                        stack[np.argmin(stack[:, 1]), :2], reference, atol=1e-7, rtol=0
                    )
                if os.getenv("PYTWINPEAKS_STRICT") == "1":
                    fixtures = json.loads(Path(__file__).with_name("lc00.json").read_text())
                    for file, digest in fixtures[strategy].items():
                        self.assertEqual(record["files"][file], digest, file)
