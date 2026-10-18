
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from model import Sequential
from layers.dense import Dense
from layers.activation import ReLU, Sigmoid
from losses.losses import BCELoss
from optimizers.sgd import SGD
from optimizers.momentum import Momentum
from optimizers.adam import Adam
from optimizers.adamw import AdamW


# --------------------------------------------------
# 1. Create a larger synthetic XOR classification task
# --------------------------------------------------

def make_dataset(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 2))

    # XOR labels: each input is classified by which
    # side of 0.5 it falls on.
    a = X[:, 0] > 0.5
    b = X[:, 1] > 0.5
    y = np.logical_xor(a, b).astype(float).reshape(-1, 1)

    return X, y


X_train, y_train = make_dataset(512, seed=100)
X_val, y_val = make_dataset(1024, seed=200)
X_test, y_test = make_dataset(2048, seed=300)


# --------------------------------------------------
# 2. Build identical initial models for each run
# --------------------------------------------------

def build_model(seed):
    np.random.seed(seed)

    model = Sequential([
        Dense(2, 8),
        ReLU(),
        Dense(8, 1),
        Sigmoid(),
    ])

    model.layers[0].b[:] = 0.1
    return model


# --------------------------------------------------
# 3. Optimizer configurations
# Each optimizer gets its own learning-rate search.
# --------------------------------------------------

def build_optimizer(name, lr):
    if name == "SGD":
        return SGD(learning_rate=lr)

    if name == "Momentum":
        return Momentum(learning_rate=lr, beta=0.9)

    if name == "Adam":
        return Adam(
            learning_rate=lr,
            beta1=0.9,
            beta2=0.999,
            epsilon=1e-8,
        )

    if name == "AdamW":
        return AdamW(
            learning_rate=lr,
            beta1=0.9,
            beta2=0.999,
            epsilon=1e-8,
            weight_decay=0.01,
        )

    raise ValueError(f"Unknown optimizer: {name}")


learning_rates = {
    "SGD": [0.01, 0.03, 0.1, 0.3],
    "Momentum": [0.01, 0.03, 0.1, 0.3],
    "Adam": [0.001, 0.003, 0.01, 0.03],
    "AdamW": [0.001, 0.003, 0.01, 0.03],
}

optimizers = ["SGD", "Momentum", "Adam", "AdamW"]
seeds = [42, 123, 2026]
max_epochs = 2000
target_loss = 0.05


# --------------------------------------------------
# 4. Evaluation helpers
# --------------------------------------------------

def binary_cross_entropy(model, X, y):
    predictions = model.forward(X)
    loss_fn = BCELoss()
    return float(loss_fn.forward(predictions, y))


def accuracy(model, X, y):
    predictions = model.forward(X)
    predicted_classes = (predictions >= 0.5).astype(int)
    return float(np.mean(predicted_classes == y))



def train_one(model, optimizer, seed):
    first_target_epoch = None

    for epoch in range(1, max_epochs + 1):
        loss_fn = BCELoss()

        predictions = model.forward(X_train)
        loss_fn.forward(predictions, y_train)

        grad = loss_fn.backward()
        model.backward(grad)
        optimizer.step(model)

        # Measure loss AFTER the parameter update.
        updated_loss = binary_cross_entropy(
            model, X_train, y_train
        )

        if (
            first_target_epoch is None
            and updated_loss <= target_loss
        ):
            first_target_epoch = epoch

    return {
        "seed": seed,
        "train_loss": binary_cross_entropy(model, X_train, y_train),
        "val_loss": binary_cross_entropy(model, X_val, y_val),
        "test_loss": binary_cross_entropy(model, X_test, y_test),
        "test_accuracy": accuracy(model, X_test, y_test),
        "epochs_to_target": first_target_epoch,
        "model": model,
    }



# --------------------------------------------------
# 5. Tune learning rates using validation loss only
# --------------------------------------------------

all_results = {}

for name in optimizers:
    print(f"\nTuning {name}...")

    candidates = []

    for lr in learning_rates[name]:
        seed_results = []

        for seed in seeds:
            model = build_model(seed)
            optimizer = build_optimizer(name, lr)

            result = train_one(model, optimizer, seed)
            seed_results.append(result)

        mean_val_loss = np.mean([r["val_loss"] for r in seed_results])

        candidates.append({
            "name": name,
            "lr": lr,
            "mean_val_loss": mean_val_loss,
            "runs": seed_results,
        })

        print(
            f"  lr={lr:<7} "
            f"mean validation loss={mean_val_loss:.6f}"
        )

    # Select hyperparameters using validation data, not test data.
    best = min(candidates, key=lambda item: item["mean_val_loss"])
    all_results[name] = best

    print(
        f"  Selected lr={best['lr']} "
        f"(mean validation loss={best['mean_val_loss']:.6f})"
    )


# --------------------------------------------------
# 6. Final comparison
# --------------------------------------------------

print("\nFINAL COMPARISON")
print("=" * 100)
print(
    f"{'Optimizer':<12} {'LR':<10} {'Train loss':<13} "
    f"{'Val loss':<13} {'Test loss':<13} {'Test acc':<12}"
)

for name, result in all_results.items():
    runs = result["runs"]

    print(
        f"{name:<12} "
        f"{result['lr']:<10.4g} "
        f"{np.mean([r['train_loss'] for r in runs]):<13.6f} "
        f"{np.mean([r['val_loss'] for r in runs]):<13.6f} "
        f"{np.mean([r['test_loss'] for r in runs]):<13.6f} "
        f"{np.mean([r['test_accuracy'] for r in runs]):<12.4f}"
    )

    epochs = [r["epochs_to_target"] for r in runs]
    reached = [e for e in epochs if e is not None]

    print(
        f"  Epochs to training loss <= {target_loss}: "
        f"{np.mean(reached):.1f} average "
        f"({len(reached)}/{len(epochs)} runs reached target)"
        if reached
        else f"  No run reached training loss <= {target_loss}"
    )


# --------------------------------------------------
# 7. Inspect final predictions from one representative run
# --------------------------------------------------

sample_X, sample_y = X_test[:10], y_test[:10]

for name, result in all_results.items():
    representative = result["runs"][0]["model"]
    predictions = representative.forward(sample_X)

    print(f"\n{name} — first 10 test predictions")

    for x, actual, predicted in zip(sample_X, sample_y, predictions):
        print(
            f"input={x} actual={int(actual[0])} "
            f"predicted={predicted[0]:.4f} "
            f"class={int(predicted[0] >= 0.5)}"
        )
