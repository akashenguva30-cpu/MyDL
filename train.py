import numpy as np
from layers.dropout import Dropout
from model import Sequential
from layers.dense import Dense
from layers.activation import ReLU, Sigmoid
from losses.losses import BCELoss
from optimizers.sgd import SGD


np.random.seed(42)


# Dataset

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([
    [0],
    [1],
    [1],
    [0]
])


# Model

model = Sequential([
    Dense(2, 4),
    ReLU(),
    Dropout(rate=0.2),
    Dense(4, 1),
    Sigmoid()
])

# Loss + optimizer

loss_fn = BCELoss()
optimizer = SGD(learning_rate=0.1)


# Training

model.fit(
    X,
    y,
    loss_fn,
    optimizer,
    epochs=10000
)


# Evaluation

predictions = model.forward(X)

print("\nPredictions:")
print(predictions)

print("\nClasses:")
print((predictions >= 0.5).astype(int))