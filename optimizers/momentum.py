
import numpy as np
from optimizers._parameters import trainable_parameters


class Momentum:
    def __init__(self, learning_rate=0.01, beta=0.9):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0 <= beta < 1:
            raise ValueError("beta must be in [0, 1)")

        self.learning_rate = learning_rate
        self.beta = beta
        self.velocities = []

    def step(self, model):
        while len(self.velocities) < len(model.layers):
            self.velocities.append(None)

        for index, layer in enumerate(model.layers):
            params = trainable_parameters(layer)

            if not params:
                continue

            if self.velocities[index] is None:
                self.velocities[index] = {
                    name: np.zeros_like(param)
                    for name, (param, grad) in params.items()
                }

            velocity = self.velocities[index]

            for name, (param, grad) in params.items():
                if grad is None:
                    continue

                velocity[name] = (
                    self.beta * velocity[name] + grad
                )
                param -= self.learning_rate * velocity[name]
