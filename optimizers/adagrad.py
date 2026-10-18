
import numpy as np


class AdaGrad:
    def __init__(self, learning_rate=0.01, epsilon=1e-8):
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.accumulators = []

    def step(self, model):
        for i, layer in enumerate(model.layers):

            # Keep optimizer state aligned with model layer indices.
            while len(self.accumulators) <= i:
                self.accumulators.append(None)

            # Skip layers without trainable parameters.
            if not hasattr(layer, "W") or not hasattr(layer, "b"):
                continue

            if layer.W is None or layer.b is None:
                continue

            # Initialize accumulators only once.
            if self.accumulators[i] is None:
                self.accumulators[i] = {
                    "W": np.zeros_like(layer.W),
                    "b": np.zeros_like(layer.b),
                }

            state = self.accumulators[i]

            # Accumulate squared gradients.
            state["W"] += layer.dW ** 2
            state["b"] += layer.db ** 2

            # Adaptive parameter updates.
            layer.W -= (
                self.learning_rate
                * layer.dW
                / (np.sqrt(state["W"]) + self.epsilon)
            )

            layer.b -= (
                self.learning_rate
                * layer.db
                / (np.sqrt(state["b"]) + self.epsilon)
            )
