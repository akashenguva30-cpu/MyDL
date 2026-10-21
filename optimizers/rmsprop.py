
import numpy as np
from optimizers._parameters import trainable_parameters


class RMSProp:
    def __init__(
        self,
        learning_rate=0.001,
        beta=0.9,
        epsilon=1e-8,
    ):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0 <= beta < 1:
            raise ValueError("beta must be in [0, 1)")
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")

        self.learning_rate = learning_rate
        self.beta = beta
        self.epsilon = epsilon
        self.accumulators = []

    def step(self, model):
        while len(self.accumulators) < len(model.layers):
            self.accumulators.append(None)

        for index, layer in enumerate(model.layers):
            params = trainable_parameters(layer)

            if not params:
                continue

            if self.accumulators[index] is None:
                self.accumulators[index] = {
                    name: np.zeros_like(param)
                    for name, (param, grad) in params.items()
                }

            state = self.accumulators[index]

            for name, (param, grad) in params.items():
                if grad is None:
                    continue

                state[name] = (
                    self.beta * state[name]
                    + (1 - self.beta) * grad ** 2
                )

                param -= (
                    self.learning_rate
                    * grad
                    / (np.sqrt(state[name]) + self.epsilon)
                )
