import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from neural_network import NeuralNetwork, make_moons  # noqa: E402


class TestNeuralNetwork(unittest.TestCase):
    def test_forward_output_shape_and_range(self):
        model = NeuralNetwork()
        probabilities = model.predict_proba(np.zeros((5, 2)))
        self.assertEqual(probabilities.shape, (5, 1))
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())

    def test_training_learns_two_moons(self):
        X, y = make_moons(n=600)
        split = int(len(X) * 0.8)
        model = NeuralNetwork(hidden_size=16, learning_rate=0.5)
        losses = model.train(X[:split], y[:split], epochs=3000)
        self.assertLess(losses[-1], losses[0])
        self.assertGreater(model.accuracy(X[split:], y[split:]), 0.9)


if __name__ == "__main__":
    unittest.main()
