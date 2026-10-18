import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from model import Sequential
from layers.dense import Dense
from layers.activation import ReLU, Sigmoid
from losses.losses import BCELoss
from optimizers.adamw import AdamW
from optimizers.lr_schedules import (
    StepDecay,
    ExponentialDecay,
    CosineDecay,
    LinearWarmup,
)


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

EPOCHS = 3000
INITIAL_LR = 0.01
MIN_LR = 0.0001
WARMUP_STEPS = 300


def build_model():
    np.random.seed(42)

    model = Sequential([
        Dense(2, 4),
        ReLU(),
        Dense(4, 1),
        Sigmoid(),
    ])

    model.layers[0].b[:] = 0.1

    return model


def train(model, optimizer, schedule, epochs=EPOCHS):
    loss_fn = BCELoss()
    losses = []
    learning_rates = []

    for step in range(epochs):
        # Update the optimizer's base learning rate.
        lr = schedule(step)
        optimizer.learning_rate = lr
        learning_rates.append(lr)

        # Measure loss before updating the parameters.
        predictions = model.forward(X)
        loss = loss_fn.forward(predictions, y)
        losses.append(float(loss))

        # Compute gradients and update parameters.
        grad = loss_fn.backward()
        model.backward(grad)
        optimizer.step(model)

    return losses, learning_rates


def constant_lr(step):
    return INITIAL_LR


# Schedule configurations.
step_decay = StepDecay(
    initial_lr=INITIAL_LR,
    gamma=0.5,
    step_size=750,
)

exponential_decay = ExponentialDecay(
    initial_lr=INITIAL_LR,
    gamma=0.997,
)

cosine_decay = CosineDecay(
    initial_lr=INITIAL_LR,
    min_lr=MIN_LR,
    total_steps=EPOCHS,
)

warmup = LinearWarmup(
    start_lr=0.001,
    peak_lr=INITIAL_LR,
    warmup_steps=WARMUP_STEPS,
)

warmup_cosine_decay = CosineDecay(
    initial_lr=INITIAL_LR,
    min_lr=MIN_LR,
    total_steps=EPOCHS - WARMUP_STEPS,
)


def warmup_cosine_schedule(step):
    if step < WARMUP_STEPS:
        return warmup.get_lr(step)

    return warmup_cosine_decay.get_lr(step - WARMUP_STEPS)


schedules = {
    "Constant": constant_lr,
    "Step decay": step_decay.get_lr,
    "Exponential": exponential_decay.get_lr,
    "Cosine decay": cosine_decay.get_lr,
    "Warmup + cosine": warmup_cosine_schedule,
}


results = {}

for name, schedule in schedules.items():
    model = build_model()

    optimizer = AdamW(
        learning_rate=INITIAL_LR,
        beta1=0.9,
        beta2=0.99,
        epsilon=1e-8,
        weight_decay=0.01,
    )

    losses, learning_rates = train(model, optimizer, schedule)

    results[name] = {
        "model": model,
        "losses": losses,
        "learning_rates": learning_rates,
    }


# Compare loss and learning rate at selected epochs.
epochs_to_show = [1, 100, 300, 500, 1000, 2000, 3000]

print("\nAdamW: Learning-Rate Schedule Comparison on XOR")
print("=" * 100)

header = f"{'Epoch':<10}"

for name in schedules:
    header += f"{name:<20}"

print(header)
print("-" * 100)

for epoch in epochs_to_show:
    index = epoch - 1
    row = f"{epoch:<10}"

    for name in schedules:
        loss = results[name]["losses"][index]
        row += f"{loss:<20.6f}"

    print(row)

print("\nFinal loss and final training learning rate")
print("-" * 65)

for name in schedules:
    losses = results[name]["losses"]
    rates = results[name]["learning_rates"]

    print(
        f"{name:<20}"
        f"Loss: {losses[-1]:.8f}    "
        f"LR: {rates[-1]:.8f}"
    )


# Verify predictions.
for name, result in results.items():
    predictions = result["model"].forward(X)

    print(f"\n{name} predictions:")

    for inputs, prediction in zip(X, predictions):
        print(f"{inputs} -> {prediction[0]:.6f}")


# Display selected learning-rate values.
print("\nLearning-rate schedule checkpoints")
print("-" * 100)

header = f"{'Epoch':<10}"

for name in schedules:
    header += f"{name:<20}"

print(header)
print("-" * 100)

for epoch in epochs_to_show:
    index = epoch - 1
    row = f"{epoch:<10}"

    for name in schedules:
        lr = results[name]["learning_rates"][index]
        row += f"{lr:<20.8f}"

    print(row)


"""
Experiment: Compare constant LR, step decay, exponential decay,
cosine decay, and warmup followed by cosine decay.

All runs use AdamW, identical initial model parameters,
the XOR dataset, and the same optimizer hyperparameters.

The experiment illustrates optimization behavior on XOR.
It does not establish which schedule generalizes best.
"""