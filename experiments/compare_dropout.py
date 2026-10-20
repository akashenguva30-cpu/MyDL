
import sys
from pathlib import Path

# Add the MyDL project root to Python's import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from model import Sequential
from layers.dense import Dense
from layers.activation import ReLU, Sigmoid
from layers.dropout import Dropout
from losses.losses import BCELoss
from optimizers.sgd import SGD


# Same initialization and dataset for both experiments
SEED = 42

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


def build_model(use_dropout):
    layers = [
        Dense(2, 4),
        ReLU(),
    ]

    if use_dropout:
        layers.append(Dropout(rate=0.2))

    layers.extend([
        Dense(4, 1),
        Sigmoid(),
    ])

    return Sequential(layers)


def run_experiment(use_dropout):
    # Reset seed so both models start from comparable weights.
    np.random.seed(SEED)

    model = build_model(use_dropout)

    loss_fn = BCELoss()
    optimizer = SGD(learning_rate=0.1)

    model.fit(
        X,
        y,
        loss_fn,
        optimizer,
        epochs=10000,
        verbose=False,
    )

    # fit() disables Dropout after training.
    predictions = model.predict(X)
    final_loss = loss_fn.forward(predictions, y)
    classes = (predictions >= 0.5).astype(int)
    accuracy = np.mean(classes == y) * 100

    return final_loss, predictions, classes, accuracy


print("=" * 50)
print("BASELINE — NO DROPOUT")
print("=" * 50)

baseline = run_experiment(use_dropout=False)

print(f"Final BCE loss: {baseline[0]:.6f}")
print(f"Accuracy:       {baseline[3]:.1f}%")
print("Predictions:")
print(baseline[1])
print("Classes:")
print(baseline[2])


print("\n" + "=" * 50)
print("DROPOUT — RATE 0.2")
print("=" * 50)

dropout = run_experiment(use_dropout=True)

print(f"Final BCE loss: {dropout[0]:.6f}")
print(f"Accuracy:       {dropout[3]:.1f}%")
print("Predictions:")
print(dropout[1])
print("Classes:")
print(dropout[2])


print("\n" + "=" * 50)
print("COMPARISON")
print("=" * 50)
print(f"{'Metric':<20}{'Baseline':>14}{'Dropout':>14}")
print("-" * 48)
print(
    f"{'Final BCE loss':<20}"
    f"{baseline[0]:>14.6f}"
    f"{dropout[0]:>14.6f}"
)
print(
    f"{'Accuracy (%)':<20}"
    f"{baseline[3]:>13.1f}%"
    f"{dropout[3]:>13.1f}%"
)
