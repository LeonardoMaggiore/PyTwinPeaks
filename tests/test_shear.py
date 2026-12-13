import unittest
import numpy as np
from pyTwinPeaks import Finder_functions as f


class TestShear(unittest.TestCase):
    def test_constant_convergence(self):
        x = np.arange(0.05, 5.0, 0.1)
        result = f.bin_prof(x, np.full_like(x, 0.2), 6, 30.0, 0.3, 0.0, 5.0, cum=1)
        r, shell, _, interior = result[:4]
        np.testing.assert_allclose(r, np.arange(0.5, 5.0, 1.0))
        np.testing.assert_allclose(interior - shell, 0, atol=1e-13)

    def test_interior_stops_at_shell_centre(self):
        result = f.bin_prof(
            [0.25, 0.75, 1.25, 1.75], [-4.0, 0.0, 1.0, 2.0], 3, 30.0, 0.3, 0.0, 2.0, cum=1
        )
        np.testing.assert_allclose(result[1], [-2.0, 1.5])
        np.testing.assert_allclose(result[3], [-4.0, -1.0])

    def test_raw_covariance_and_zero_variance(self):
        a = np.array([[1.0, 2.0, 4.0], [1.0, 3.0, 5.0], [1.0, 4.0, 5.0]])
        cov, diag, sd, corr = f.calculate_covariance_matrix(a)
        np.testing.assert_allclose(cov, np.cov(a, rowvar=False))
        np.testing.assert_allclose(sd**2, diag)
        self.assertTrue(np.all(np.isnan(corr[0])))

    def test_bootstrap_reproducible_and_isolated(self):
        state = np.random.get_state()
        with f.bootstrap_random_state(112):
            first = np.random.randint(1000, size=32)
        with f.bootstrap_random_state(112):
            second = np.random.randint(1000, size=32)
        np.testing.assert_array_equal(first, second)
        restored = np.random.get_state()
        np.testing.assert_equal(state, restored)
