"""Checks for the physical quantity estimated by the traditional baseline."""
import importlib.util
import unittest
from pathlib import Path
import numpy as np

class BaselineChecks(unittest.TestCase):
    def test_peak_spacing_is_invariant_to_contact_offset(self):
        path = Path(__file__).with_name('compare.py')
        self.assertTrue(path.exists(), 'Baseline implementation has not been created yet')
        spec = importlib.util.spec_from_file_location('compare', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        u = np.linspace(0, 85, 341)
        for offset in [0.0, 2.3, 5.1]:
            current = np.cos(2*np.pi*(u-offset)/11.5)
            estimates = mod.peak_estimates(u, current)
            for value in estimates:
                self.assertLess(abs(value-11.5), 0.15)

    def test_flat_curve_does_not_produce_a_fabricated_estimate(self):
        path = Path(__file__).with_name('compare.py')
        self.assertTrue(path.exists(), 'Baseline implementation has not been created yet')
        spec = importlib.util.spec_from_file_location('compare', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        u = np.linspace(0, 85, 171)
        self.assertTrue(all(np.isnan(x) for x in mod.peak_estimates(u, np.ones_like(u))))

if __name__ == '__main__':
    unittest.main()
