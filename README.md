# Neural Network from Scratch

A **multi-layer perceptron built entirely from scratch with NumPy** — forward propagation, backpropagation with hand-derived gradients, and gradient descent are all implemented manually. No TensorFlow, no PyTorch, no scikit-learn.

## What it does

- Generates the classic **two-moons** dataset, which a straight line cannot separate
- Architecture: 2 inputs → 16 tanh hidden neurons → 1 sigmoid output
- Trains with binary cross-entropy loss and full-batch gradient descent
- Tracks loss during training and reports train/test accuracy
- Plots the learned decision boundary

## Results

| | Accuracy |
|---|---|
| Before training | 66.7% |
| Train set | 97.9% |
| Test set | **96.7%** |

Loss fell from 0.662 to 0.053 over 3,000 epochs.

![Decision boundary](decision_boundary.png)

## How to run

```bash
pip install -r requirements.txt
python main.py
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## Project structure

```
├── src/neural_network.py  # dataset, network, forward/backprop, training
├── main.py                # training run, metrics and decision-boundary plot
├── decision_boundary.png  # learned decision boundary
├── results.json           # accuracy and loss history
└── tests/                 # unit tests
```

## Concepts used

Neural networks · forward propagation · backpropagation · chain rule · gradient descent · tanh & sigmoid activations · binary cross-entropy · decision boundaries

## Future improvements

- Mini-batch training and learning-rate schedules
- Deeper networks with ReLU and dropout
- Train on MNIST handwritten digits

---

Built by [Mihir Gojiya](https://github.com/mihirgojiya295-glitch) — B.Tech CSE (AI), Parul University, 2026.
