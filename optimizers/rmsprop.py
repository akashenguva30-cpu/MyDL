
import numpy as np


class RMSProp:
    def __init__(self, learning_rate=0.001, beta=0.9, epsilon=1e-8):
        self.learning_rate = learning_rate
        self.beta = beta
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

            # Initialize moving averages only once.
            if self.accumulators[i] is None:
                self.accumulators[i] = {
                    "W": np.zeros_like(layer.W),
                    "b": np.zeros_like(layer.b),
                }

            state = self.accumulators[i]

            # Update exponential moving averages of squared gradients.
            state["W"] = (
                self.beta * state["W"]
                + (1 - self.beta) * layer.dW ** 2
            )

            state["b"] = (
                self.beta * state["b"]
                + (1 - self.beta) * layer.db ** 2
            )

            # Adapt each parameter's update using its moving average.
            layer.W -= (
                self.learning_rate * layer.dW
                / (np.sqrt(state["W"]) + self.epsilon)
            )

            layer.b -= (
                self.learning_rate * layer.db
                / (np.sqrt(state["b"]) + self.epsilon)
            )
