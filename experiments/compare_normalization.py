
import sys
from pathlib import Path

# Add the MyDL project root to Python's import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt

from model import Sequential
from layers.dense import Dense
from layers.activation import ReLU, Sigmoid
from layers.batchnorm import BatchNorm
from layers.layernorm import LayerNorm
from losses.losses import BCELoss
from optimizers.sgd import SGD


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42
SAMPLES = 512
INPUT_DIM = 8
HIDDEN_DIM = 32
EPOCHS = 500
LEARNING_RATE = 0.03


# --------------------------------------------------
# Synthetic binary-classification dataset
# --------------------------------------------------

def make_dataset():
    rng = np.random.default_rng(SEED)

    X = rng.normal(size=(SAMPLES, INPUT_DIM))

    # Create a nonlinear classification problem.
    signal = (
        1.5 * X[:, 0]
        - 1.2 * X[:, 1]
        + 0.8 * X[:, 2] * X[:, 3]
        - 0.7 * X[:, 4] ** 2
    )

    probabilities = 1.0 / (1.0 + np.exp(-signal))
    y = (rng.random(SAMPLES) < probabilities).astype(float).reshape(-1, 1)

    return X, y


# --------------------------------------------------
# Model factory
# --------------------------------------------------

def build_model(normalization):
    layers = [
        Dense(INPUT_DIM, HIDDEN_DIM, init="he")
    ]

    if normalization == "batchnorm":
        layers.append(BatchNorm())
    elif normalization == "layernorm":
        layers.append(LayerNorm())
    elif normalization != "none":
        raise ValueError(f"Unknown normalization: {normalization}")

    layers.extend([
        ReLU(),
        Dense(HIDDEN_DIM, 1, init="xavier_uniform"),
        Sigmoid(),
    ])

    return Sequential(layers)


def copy_initial_weights(source, destination):
    """Give each model identical initial Dense parameters."""
    source_dense = [layer for layer in source.layers if isinstance(layer, Dense)]
    destination_dense = [
        layer for layer in destination.layers if isinstance(layer, Dense)
    ]

    for src, dst in zip(source_dense, destination_dense):
        dst.W = src.W.copy()
        dst.b = src.b.copy()


# --------------------------------------------------
# Explicit training loop to record every epoch's loss
# --------------------------------------------------

def train_and_record(model, X, y):
    loss_fn = BCELoss()
    optimizer = SGD(learning_rate=LEARNING_RATE)
    losses = []

    for _ in range(EPOCHS):
        # Training-mode forward pass.
        for layer in model.layers:
            if hasattr(layer, "training"):
                layer.training = True

        predictions = model.forward(X)
        loss = loss_fn.forward(predictions, y)
        losses.append(float(loss))

        grad = loss_fn.backward()
        model.backward(grad)
        optimizer.step(model)

    # Store the final training loss using inference behavior.
    for layer in model.layers:
        if hasattr(layer, "training"):
            layer.training = False

    final_predictions = model.forward(X)
    final_loss = loss_fn.forward(final_predictions, y)

    return losses, float(final_loss)


# --------------------------------------------------
# Run comparison
# --------------------------------------------------

def main():
    X, y = make_dataset()

    configurations = [
        ("none", "No normalization"),
        ("batchnorm", "BatchNorm"),
        ("layernorm", "LayerNorm"),
    ]

    models = {}

    # Build one reference model, then copy its Dense weights.
    np.random.seed(SEED)
    reference = build_model("none")

    for normalization, label in configurations:
        model = build_model(normalization)
        copy_initial_weights(reference, model)
        models[label] = model

    results = {}

    for _, label in configurations:
        print(f"Training: {label}")

        losses, final_loss = train_and_record(
            models[label], X, y
        )

        results[label] = losses

        print(f"  Initial loss: {losses[0]:.6f}")
        print(f"  Final training-mode loss: {losses[-1]:.6f}")
        print(f"  Final inference-mode loss: {final_loss:.6f}")

    # Plot loss curves.
    plt.figure(figsize=(10, 6))

    for label, losses in results.items():
        plt.plot(losses, label=label)

    plt.xlabel("Epoch")
    plt.ylabel("Binary cross-entropy loss")
    plt.title("MyDL: Training with Different Normalization Methods")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("experiments/normalization_comparison.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
