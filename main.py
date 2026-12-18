"""Train the from-scratch neural network on the two-moons problem."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from neural_network import NeuralNetwork, make_moons  # noqa: E402


def main() -> None:
    X, y = make_moons(n=600)
    split = int(len(X) * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    model = NeuralNetwork(hidden_size=16, learning_rate=0.5)
    print(f"Accuracy before training: {model.accuracy(X_test, y_test):.1%}")
    losses = model.train(X_train, y_train, epochs=3000)
    print("Loss during training:", losses)
    print(f"Train accuracy: {model.accuracy(X_train, y_train):.1%}")
    print(f"Test accuracy:  {model.accuracy(X_test, y_test):.1%}")

    results = {
        "train_accuracy": round(model.accuracy(X_train, y_train), 3),
        "test_accuracy": round(model.accuracy(X_test, y_test), 3),
        "loss_history": losses,
    }
    Path(__file__).parent.joinpath("results.json").write_text(json.dumps(results, indent=2))
    _plot(model, X, y)


def _plot(model: NeuralNetwork, X, y) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed — skipping decision-boundary plot.")
        return

    xx, yy = np.meshgrid(np.linspace(-1.5, 2.5, 300), np.linspace(-1, 1.5, 300))
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    probabilities = model.predict_proba(grid).reshape(xx.shape)

    plt.figure(figsize=(7, 5))
    plt.contourf(xx, yy, probabilities, levels=20, cmap="RdYlBu", alpha=0.7)
    plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap="RdYlBu", edgecolors="k", s=18)
    plt.title("Neural Network Decision Boundary (Two Moons)")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    output = Path(__file__).parent / "decision_boundary.png"
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    print(f"Saved plot to {output}")


if __name__ == "__main__":
    main()
