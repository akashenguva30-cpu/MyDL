import numpy as np

from model import Sequential
from layers.dense import Dense
from layers.activation import ReLU, Sigmoid
from losses.losses import BCELoss
from gradient_check import check_gradient


np.random.seed(42)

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


model = Sequential([
    Dense(2, 4),
    ReLU(),
    Dense(4, 1),
    Sigmoid()
])

# Avoid ReLU's nondifferentiable point at zero
model.layers[0].b[:] = 0.1

loss_fn = BCELoss()

check_gradient(model, loss_fn, X, y)