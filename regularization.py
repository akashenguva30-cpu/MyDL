
import numpy as np


class Regularization:
    """L1 and L2 regularization for Dense-layer weights."""

    def __init__(self, method=None, strength=0.0):
        if method not in (None, "l1", "l2"):
            raise ValueError("method must be None, 'l1', or 'l2'")

        if strength < 0:
            raise ValueError("strength must be non-negative")

        self.method = method
        self.strength = strength

    def penalty(self, model):
        if self.method is None or self.strength == 0:
            return 0.0

        total = 0.0

        for layer in model.layers:
            if not hasattr(layer, "W"):
                continue

            if self.method == "l1":
                total += np.sum(np.abs(layer.W))
            elif self.method == "l2":
                total += 0.5 * np.sum(layer.W ** 2)

        return self.strength * total

    def gradient(self, weights):
        if self.method is None or self.strength == 0:
            return np.zeros_like(weights)

        if self.method == "l1":
            return self.strength * np.sign(weights)

        return self.strength * weights
