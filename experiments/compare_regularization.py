import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from model import Sequential
from layers.dense import Dense
from layers.activation import ReLU, Sigmoid
from losses.losses import BCELoss
from optimizers.sgd import SGD
from regularization import Regularization


X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=float)


def build_model(seed=42):
    np.random.seed(seed)

    return Sequential([
        Dense(2, 4),
        ReLU(),
        Dense(4, 1),
        Sigmoid()
    ])


def evaluate(name, method=None, strength=0.0):
    model = build_model()

    loss_fn = BCELoss()
    optimizer = SGD(learning_rate=0.1)
    reg = Regularization(method, strength)

    model.fit(
        X, y,
        loss_fn,
        optimizer,
        epochs=10000,
        verbose=False,
        regularization=reg
    )

    predictions = model.forward(X)
    data_loss = loss_fn.forward(predictions, y)
    penalty = reg.penalty(model)
    total_loss = data_loss + penalty

    weights = [
        layer.W
        for layer in model.layers
        if hasattr(layer, "W")
    ]

    weight_norm = np.sqrt(
        sum(np.sum(W ** 2) for W in weights)
    )

    print(f"\n{'=' * 40}")
    print(name)
    print(f"{'=' * 40}")
    print(f"Data loss:       {data_loss:.6f}")
    print(f"Penalty:         {penalty:.6f}")
    print(f"Total objective: {total_loss:.6f}")
    print(f"Weight L2 norm:  {weight_norm:.6f}")
    print("Predictions:")
    print(np.round(predictions.ravel(), 4))
    print("Classes:")
    print((predictions >= 0.5).astype(int).ravel())

    return model


if __name__ == "__main__":
    evaluate("Baseline — No regularization")

    evaluate(
        "L1 regularization",
        method="l1",
        strength=0.001
    )

    evaluate(
        "L2 regularization",
        method="l2",
        strength=0.001
    )
