
import sys
from pathlib import Path

# Add the MyDL project root to Python's import path.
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


# XOR dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
])

y = np.array([
    [0],
    [1],
    [1],
    [0],
])


def build_model():
    # Every model starts with identical parameters.
    np.random.seed(42)

    model = Sequential([
        Dense(2, 4),
        ReLU(),
        Dense(4, 1),
        Sigmoid(),
    ])

    # Avoid starting the first layer at the ReLU zero point.
    model.layers[0].b[:] = 0.1

    return model


def train(model, optimizer, epochs=3000):
    loss_fn = BCELoss()
    losses = []

    for _ in range(epochs):
        # Record loss at the current parameters.
        y_pred = model.forward(X)
        loss = loss_fn.forward(y_pred, y)
        losses.append(float(loss))

        if isinstance(optimizer, Nesterov):

            # NAG evaluates gradients at look-ahead parameters.
            def gradient_fn():
                lookahead_pred = model.forward(X)
                loss_fn.forward(lookahead_pred, y)
                grad = loss_fn.backward()
                model.backward(grad)

            optimizer.step(model, gradient_fn)

        else:
            grad = loss_fn.backward()
            model.backward(grad)
            optimizer.step(model)

    return losses


# Build identical starting models.
model_sgd = build_model()
model_momentum = build_model()
model_nag = build_model()
model_adagrad = build_model()
model_rmsprop = build_model()
model_adam = build_model()
model_adamw = build_model()


# Configure optimizers.
optimizer_sgd = SGD(learning_rate=0.1)

optimizer_momentum = Momentum(
    learning_rate=0.1,
    beta=0.9,
)

optimizer_nag = Nesterov(
    learning_rate=0.1,
    beta=0.9,
)

optimizer_adagrad = AdaGrad(learning_rate=0.1)

optimizer_rmsprop = RMSProp(
    learning_rate=0.01,
    beta=0.9,
)

optimizer_adam = Adam(
    learning_rate=0.01,
    beta1=0.9,
    beta2=0.99,
    epsilon=1e-8,
)

optimizer_adamw = AdamW(
    learning_rate=0.01,
    beta1=0.9,
    beta2=0.99,
    epsilon=1e-8,
    weight_decay=0.01,
)


# Train all seven optimizers.
sgd_losses = train(model_sgd, optimizer_sgd)
momentum_losses = train(model_momentum, optimizer_momentum)
nag_losses = train(model_nag, optimizer_nag)
adagrad_losses = train(model_adagrad, optimizer_adagrad)
rmsprop_losses = train(model_rmsprop, optimizer_rmsprop)
adam_losses = train(model_adam, optimizer_adam)
adamw_losses = train(model_adamw, optimizer_adamw)


# Store results together for consistent reporting.
results = {
    "SGD": (model_sgd, sgd_losses),
    "Momentum": (model_momentum, momentum_losses),
    "NAG": (model_nag, nag_losses),
    "AdaGrad": (model_adagrad, adagrad_losses),
    "RMSProp": (model_rmsprop, rmsprop_losses),
    "Adam": (model_adam, adam_losses),
    "AdamW": (model_adamw, adamw_losses),
}


def show_predictions(name, model):
    predictions = model.forward(X)

    print(f"\n{name} predictions:")
    for inputs, prediction in zip(X, predictions):
        print(f"{inputs} -> {prediction[0]:.6f}")


# Compare loss at selected epochs.
print("\nOptimizer Comparison on XOR")
print("-" * 115)

header = f"{'Epoch':<10}"
for name in results:
    header += f"{name:<15}"
print(header)
print("-" * 115)

epochs_to_show = [1, 100, 500, 1000, 2000, 3000]

for epoch in epochs_to_show:
    i = epoch - 1
    row = f"{epoch:<10}"

    for _, losses in results.values():
        row += f"{losses[i]:<15.6f}"

    print(row)

print("-" * 115)
print("\nFinal losses:")

for name, (_, losses) in results.items():
    print(f"{name:<10}: {losses[-1]:.8f}")


# Show predictions for every trained model.
for name, (model, _) in results.items():
    show_predictions(name, model)


def inspect_model(name, model):
    print(f"\n--- {name} diagnostics ---")

    hidden_pre = model.layers[0].forward(X)
    hidden = model.layers[1].forward(hidden_pre)

    print("Hidden pre-activations:")
    print(hidden_pre)

    print("\nHidden ReLU activations:")
    print(hidden)

    loss_fn = BCELoss()
    predictions = model.forward(X)
    loss_fn.forward(predictions, y)

    grad = loss_fn.backward()
    model.backward(grad)

    print("\nFirst Dense layer weight gradients:")
    print(model.layers[0].dW)

    print("\nFirst Dense layer bias gradients:")
    print(model.layers[0].db)

    output_layer = model.layers[2]

    print("\nOutput layer weights:")
    print(output_layer.W)

    print("\nOutput layer bias:")
    print(output_layer.b)

    print("\nOutput layer weight gradients:")
    print(output_layer.dW)

    print("\nOutput layer bias gradients:")
    print(output_layer.db)


# Retain the previous optimizer diagnostics.
for name in [
    "SGD",
    "Momentum",
    "NAG",
    "AdaGrad",
    "Adam",
    "AdamW",
]:
    inspect_model(name, results[name][0])


# AdaGrad effective learning-rate diagnostics.
print("\nAdaGrad effective learning rates")

for i, state in enumerate(optimizer_adagrad.accumulators):
    if state is None:
        continue

    print(f"\nLayer {i}:")

    G_W = state["W"]
    active_W = G_W > 1e-16

    if np.any(active_W):
        lr_W = optimizer_adagrad.learning_rate / (
            np.sqrt(G_W[active_W]) + optimizer_adagrad.epsilon
        )
        print(
            f"Active weight LR range: "
            f"{lr_W.min():.8f} to {lr_W.max():.8f}"
        )
    else:
        print("No active weight gradients.")

    G_b = state["b"]
    active_b = G_b > 1e-16

    if np.any(active_b):
        lr_b = optimizer_adagrad.learning_rate / (
            np.sqrt(G_b[active_b]) + optimizer_adagrad.epsilon
        )
        print(
            f"Active bias LR range: "
            f"{lr_b.min():.8f} to {lr_b.max():.8f}"
        )
    else:
        print("No active bias gradients.")


"""
Experiment: Compare SGD, Momentum, NAG, AdaGrad, RMSProp,
Adam, and AdamW on XOR.

All models use identical initial parameters, architecture,
dataset, and 3000 training epochs.

Adam and AdamW use the same learning rate and moment
hyperparameters. AdamW additionally uses decoupled weight
decay of 0.01.

This experiment compares optimization behavior on XOR;
it does not establish which optimizer generalizes best.
See notes/chapter_7_optimization.md for the analysis.
"""
