
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from model import Sequential
from layers.dense import Dense
from layers.activation import ReLU, Sigmoid
from losses.losses import BCELoss
from optimizers.adam import Adam


X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
], dtype=float)

y = np.array([[0], [1], [1], [0]], dtype=float)

EPOCHS = 3000
SEEDS = range(10)


def build_model(initialization, seed):
    np.random.seed(seed)

    if initialization == "mixed":
        model = Sequential([
            Dense(2, 4, init="he"),
            ReLU(),
            Dense(4, 1, init="xavier_uniform"),
            Sigmoid(),
        ])
    else:
        model = Sequential([
            Dense(2, 4, init=initialization),
            ReLU(),
            Dense(4, 1, init=initialization),
            Sigmoid(),
        ])

    model.layers[0].b[:] = 0.1
    return model


def run_once(initialization, seed):
    model = build_model(initialization, seed)
    optimizer = Adam(learning_rate=0.001)
    loss_fn = BCELoss()

    losses = []

    for _ in range(EPOCHS):
        predictions = model.forward(X)
        loss = loss_fn.forward(predictions, y)
        losses.append(float(loss))

        grad = loss_fn.backward()
        model.backward(grad)
        optimizer.step(model)

    predictions = model.forward(X)
    final_loss = float(loss_fn.forward(predictions, y))

    return final_loss, predictions.ravel()


def main():
    results = {}

    for initialization in ("he", "xavier_uniform", "mixed"):
        losses = []
        successful_runs = 0

        print(f"\nInitialization: {initialization}")

        for seed in SEEDS:
            loss, predictions = run_once(initialization, seed)
            losses.append(loss)

            correct = np.array_equal(
                (predictions >= 0.5).astype(int),
                y.ravel().astype(int),
            )
            successful_runs += int(correct)

            print(
                f"Seed {seed:2d} | "
                f"loss={loss:.6f} | "
                f"predictions={np.round(predictions, 3)}"
            )

        results[initialization] = (losses, successful_runs)

    print("\n========== SUMMARY ==========")

    for initialization, (losses, successes) in results.items():
        print(
            f"{initialization:15s} | "
            f"mean loss={np.mean(losses):.6f} | "
            f"std loss={np.std(losses):.6f} | "
            f"XOR successes={successes}/{len(SEEDS)}"
        )


if __name__ == "__main__":
    main()
