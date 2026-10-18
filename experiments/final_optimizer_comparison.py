
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from model import Sequential
from layers.dense import Dense
from layers.activation import ReLU, Sigmoid
from losses.losses import BCELoss
from optimizers.sgd import SGD
from optimizers.momentum import Momentum
from optimizers.nesterov import Nesterov
from optimizers.adagrad import AdaGrad
from optimizers.rmsprop import RMSProp
from optimizers.adam import Adam
from optimizers.adamw import AdamW


# ==================================================
# 1. Dataset: synthetic XOR
# ==================================================

def make_dataset(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 2))

    a = X[:, 0] > 0.5
    b = X[:, 1] > 0.5
    y = np.logical_xor(a, b).astype(float).reshape(-1, 1)

    return X, y


X_train, y_train = make_dataset(512, 100)
X_val, y_val = make_dataset(1024, 200)
X_test, y_test = make_dataset(2048, 300)


# ==================================================
# 2. Model
# ==================================================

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


# ==================================================
# 3. Optimizer configurations
# ==================================================

def build_optimizer(name, lr):
    if name == "SGD":
        return SGD(learning_rate=lr)

    if name == "Momentum":
        return Momentum(learning_rate=lr, beta=0.9)

    if name == "NAG":
        return Nesterov(learning_rate=lr, beta=0.9)

    if name == "AdaGrad":
        return AdaGrad(learning_rate=lr)

    if name == "RMSProp":
        return RMSProp(learning_rate=lr, beta=0.9)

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


# These are candidate ranges, not universal best values.
learning_rates = {
    "SGD":      [0.01, 0.03, 0.1, 0.3],
    "Momentum": [0.01, 0.03, 0.1, 0.3],
    "NAG":      [0.01, 0.03, 0.1, 0.3],
    "AdaGrad":  [0.01, 0.03, 0.1, 0.3],
    "RMSProp":  [0.001, 0.003, 0.01, 0.03],
    "Adam":     [0.001, 0.003, 0.01, 0.03],
    "AdamW":    [0.001, 0.003, 0.01, 0.03],
}

optimizer_names = list(learning_rates)
seeds = [42, 123, 2026]

MAX_EPOCHS = 2000
TARGET_LOSS = 0.05


# ==================================================
# 4. Evaluation
# ==================================================

def calculate_loss(model, X, y):
    loss_fn = BCELoss()
    predictions = model.forward(X)
    return float(loss_fn.forward(predictions, y))


def calculate_accuracy(model, X, y):
    predictions = model.forward(X)
    predicted_classes = (predictions >= 0.5).astype(int)
    return float(np.mean(predicted_classes == y))


# ==================================================
# 5. Training
# ==================================================

def train_one(name, lr, seed):
    model = build_model(seed)
    optimizer = build_optimizer(name, lr)
    loss_fn = BCELoss()

    train_losses = []
    epochs_to_target = None

    start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        predictions = model.forward(X_train)
        loss = loss_fn.forward(predictions, y_train)

        grad = loss_fn.backward()

        if isinstance(optimizer, Nesterov):

            def gradient_fn():
                lookahead_predictions = model.forward(X_train)
                loss_fn.forward(lookahead_predictions, y_train)
                lookahead_grad = loss_fn.backward()
                model.backward(lookahead_grad)

            optimizer.step(model, gradient_fn)

        else:
            model.backward(grad)
            optimizer.step(model)

        # Record loss after the parameter update.
        updated_loss = calculate_loss(model, X_train, y_train)
        train_losses.append(updated_loss)

        if (
            epochs_to_target is None
            and updated_loss <= TARGET_LOSS
        ):
            epochs_to_target = epoch

    elapsed = time.perf_counter() - start

    return {
        "name": name,
        "lr": lr,
        "seed": seed,
        "model": model,
        "train_losses": train_losses,
        "epochs_to_target": epochs_to_target,
        "runtime": elapsed,
        "train_loss": calculate_loss(model, X_train, y_train),
        "val_loss": calculate_loss(model, X_val, y_val),
    }


# ==================================================
# 6. Tune learning rates using validation loss
# ==================================================

tuning_results = {}

for name in optimizer_names:
    print(f"\nTuning {name}")
    candidates = []

    for lr in learning_rates[name]:
        runs = [
            train_one(name, lr, seed)
            for seed in seeds
        ]

        mean_val_loss = float(
            np.mean([run["val_loss"] for run in runs])
        )

        mean_train_loss = float(
            np.mean([run["train_loss"] for run in runs])
        )

        mean_runtime = float(
            np.mean([run["runtime"] for run in runs])
        )

        reached = [
            run["epochs_to_target"]
            for run in runs
            if run["epochs_to_target"] is not None
        ]

        mean_epochs = (
            float(np.mean(reached))
            if reached
            else None
        )

        candidate = {
            "name": name,
            "lr": lr,
            "runs": runs,
            "mean_val_loss": mean_val_loss,
            "mean_train_loss": mean_train_loss,
            "mean_runtime": mean_runtime,
            "mean_epochs": mean_epochs,
            "target_runs": len(reached),
        }

        candidates.append(candidate)

        print(
            f"  LR={lr:<7g} "
            f"train={mean_train_loss:.5f} "
            f"val={mean_val_loss:.5f} "
            f"runtime={mean_runtime:.2f}s"
        )

    # Validation loss selects the learning rate.
    best = min(
        candidates,
        key=lambda candidate: candidate["mean_val_loss"],
    )

    tuning_results[name] = best

    print(
        f"  Selected LR={best['lr']}; "
        f"mean validation loss={best['mean_val_loss']:.6f}"
    )


# ==================================================
# 7. Final comparison
# ==================================================

print("\n\nFINAL OPTIMIZER COMPARISON")
print("=" * 115)

print(
    f"{'Optimizer':<12}"
    f"{'LR':<10}"
    f"{'Train loss':<13}"
    f"{'Val loss':<13}"
    f"{'Test loss':<13}"
    f"{'Test acc':<11}"
    f"{'Runtime(s)':<13}"
)

final_results = {}

for name, selected in tuning_results.items():
    runs = selected["runs"]

    # Test data is used only for final evaluation.
    test_losses = [
        calculate_loss(run["model"], X_test, y_test)
        for run in runs
    ]

    test_accuracies = [
        calculate_accuracy(run["model"], X_test, y_test)
        for run in runs
    ]

    final_results[name] = {
        **selected,
        "mean_test_loss": float(np.mean(test_losses)),
        "mean_test_accuracy": float(np.mean(test_accuracies)),
        "test_loss_std": float(np.std(test_losses)),
        "test_accuracy_std": float(np.std(test_accuracies)),
    }

    result = final_results[name]

    print(
        f"{name:<12}"
        f"{result['lr']:<10.4g}"
        f"{result['mean_train_loss']:<13.6f}"
        f"{result['mean_val_loss']:<13.6f}"
        f"{result['mean_test_loss']:<13.6f}"
        f"{result['mean_test_accuracy']:<11.4f}"
        f"{result['mean_runtime']:<13.2f}"
    )


# ==================================================
# 8. Convergence summary
# ==================================================

print("\nCONVERGENCE SUMMARY")
print("-" * 85)

for name, result in final_results.items():
    if result["mean_epochs"] is None:
        epoch_text = f"No run reached target in {MAX_EPOCHS} epochs"
    else:
        epoch_text = (
            f"{result['mean_epochs']:.1f} mean epochs; "
            f"{result['target_runs']}/{len(seeds)} runs reached target"
        )

    print(f"{name:<12} {epoch_text}")


# ==================================================
# 9. Training-loss snapshots
# ==================================================

print("\nTRAINING-LOSS SNAPSHOTS")
print("-" * 90)

epochs_to_show = [1, 100, 500, 1000, 2000]

header = f"{'Epoch':<10}"
for name in optimizer_names:
    header += f"{name:<13}"
print(header)

for epoch in epochs_to_show:
    row = f"{epoch:<10}"

    for name in optimizer_names:
        runs = final_results[name]["runs"]
        mean_loss = np.mean([
            run["train_losses"][epoch - 1]
            for run in runs
        ])
        row += f"{mean_loss:<13.6f}"

    print(row)


# ==================================================
# 10. Predictions from one representative run
# ==================================================

print("\nPREDICTIONS ON FOUR CLASSIC XOR INPUTS")
print("-" * 85)

X_classic = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
])

y_classic = np.array([
    [0],
    [1],
    [1],
    [0],
])

for name, result in final_results.items():
    model = result["runs"][0]["model"]
    predictions = model.forward(X_classic)

    print(f"\n{name} (LR={result['lr']})")

    for x, prediction, actual in zip(
        X_classic, predictions, y_classic
    ):
        print(
            f"{x} -> {prediction[0]:.6f} "
            f"(actual={int(actual[0])})"
        )


# ==================================================
# 11. Final experiment summary
# ==================================================

print("\nEXPERIMENT NOTES")
print("- Same architecture, training data, validation data and test data.")
print("- Same initial parameters for corresponding random seeds.")
print("- Learning rates selected by mean validation loss.")
print("- Final test metrics reported only after configuration selection.")
print("- Runtime includes training but excludes dataset generation and evaluation.")
print("- Results describe this synthetic task; they do not establish a universal winner.")
