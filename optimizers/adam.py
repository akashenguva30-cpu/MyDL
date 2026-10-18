
import numpy as np


class Adam:
    def __init__(
        self,
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
    ):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        # Optimizer state is maintained separately for each model layer.
        self.first_moments = []
        self.second_moments = []
        self.t = 0

    def step(self, model):
        self.t += 1

        for i, layer in enumerate(model.layers):
            # Keep optimizer state aligned with model layer indices.
            while len(self.first_moments) <= i:
                self.first_moments.append(None)
                self.second_moments.append(None)

            # Skip layers without trainable parameters.
            if not hasattr(layer, "W") or not hasattr(layer, "b"):
                continue

            if layer.W is None or layer.b is None:
                continue

            # Initialize moment arrays only once.
            if self.first_moments[i] is None:
                self.first_moments[i] = {
                    "W": np.zeros_like(layer.W),
                    "b": np.zeros_like(layer.b),
                }
                self.second_moments[i] = {
                    "W": np.zeros_like(layer.W),
                    "b": np.zeros_like(layer.b),
                }

            m = self.first_moments[i]
            v = self.second_moments[i]

            # First moment: exponential moving average of gradients.
            m["W"] = (
                self.beta1 * m["W"]
                + (1 - self.beta1) * layer.dW
            )
            m["b"] = (
                self.beta1 * m["b"]
                + (1 - self.beta1) * layer.db
            )

            # Second moment: exponential moving average of squared gradients.
            v["W"] = (
                self.beta2 * v["W"]
                + (1 - self.beta2) * layer.dW ** 2
            )
            v["b"] = (
                self.beta2 * v["b"]
                + (1 - self.beta2) * layer.db ** 2
            )

            # Bias correction.
            m_hat_W = m["W"] / (1 - self.beta1 ** self.t)
            m_hat_b = m["b"] / (1 - self.beta1 ** self.t)

            v_hat_W = v["W"] / (1 - self.beta2 ** self.t)
            v_hat_b = v["b"] / (1 - self.beta2 ** self.t)

            # Parameter updates.
            layer.W -= (
                self.learning_rate * m_hat_W
                / (np.sqrt(v_hat_W) + self.epsilon)
            )
            layer.b -= (
                self.learning_rate * m_hat_b
                / (np.sqrt(v_hat_b) + self.epsilon)
            )
