import math
from pathlib import Path
import tempfile
import unittest

from network import Network, cross_entropy, dataset, experiment, sigmoid


class NetworkTests(unittest.TestCase):
    def test_gradient_against_finite_differences(self):
        m = Network(3)
        sample = (0.35, -0.52, 1)
        def loss():
            return cross_entropy(m.forward(*sample[:2])[1], sample[2])
        gradients, db = m.gradients(*sample)
        eps = 1e-5
        for row, grad in zip(m.units, gradients):
            for j, expected in enumerate(grad):
                old = row[j]
                row[j] = old + eps
                high = loss()
                row[j] = old - eps
                low = loss()
                row[j] = old
                self.assertAlmostEqual((high - low) / (2 * eps), expected, places=7)
        m.bias = eps
        high = loss()
        m.bias = -eps
        self.assertAlmostEqual((high - loss()) / (2 * eps), db, places=7)

    def test_extreme_logits(self):
        for z in [-10000, 10000]:
            self.assertTrue(0 <= sigmoid(z) <= 1)
            self.assertTrue(math.isfinite(cross_entropy(z, 1)))

    def test_disjoint_samples(self):
        self.assertFalse(set(dataset("rings", 240, 100)) & set(dataset("rings", 120, 200)))

    def test_rings(self):
        m, history, test = experiment()
        self.assertLess(history[-1], history[0] / 2)
        self.assertGreater(m.metrics(test)[1], .9)

    def test_xor(self):
        m, _, test = experiment("xor")
        self.assertGreater(m.metrics(test)[1], .9)
        for x, y in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
            self.assertEqual(m.predict(x, y) >= .5, x != y)

    def test_roundtrip(self):
        m, _, _ = experiment(epochs=2)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.json"
            m.save(path)
            self.assertEqual(m.predict(1, 0), Network.load(path).predict(1, 0))

    def test_reproducible(self):
        a, _, _ = experiment(epochs=1)
        b, _, _ = experiment(epochs=1)
        self.assertEqual(a.units, b.units)

    def test_bad_parameters(self):
        with self.assertRaises(ValueError):
            Network(0)
        with self.assertRaises(ValueError):
            Network().fit([(0, 1, 1)], rate=0)
