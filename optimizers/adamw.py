
import numpy as np
from optimizers._parameters import trainable_parameters


class AdamW:
    def __init__(
        self,
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
        weight_decay=0.01,
    ):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.first_moments = []
        self.second_moments = []
        self.t = 0

    def step(self, model):
        self.t += 1

        for i, layer in enumerate(model.layers):
            while len(self.first_moments) <= i:
                self.first_moments.append(None)
                self.second_moments.append(None)

            params = trainable_parameters(layer)
            if not params:
                continue

            if self.first_moments[i] is None:
                self.first_moments[i] = {
                    name: np.zeros_like(param)
                    for name, (param, _) in params.items()
                }
                self.second_moments[i] = {
                    name: np.zeros_like(param)
                    for name, (param, _) in params.items()
                }

            m = self.first_moments[i]
            v = self.second_moments[i]

            for name, (param, grad) in params.items():
                m[name] = (
                    self.beta1 * m[name] + (1 - self.beta1) * grad
                )
                v[name] = (
                    self.beta2 * v[name] + (1 - self.beta2) * grad**2
                )

                m_hat = m[name] / (1 - self.beta1**self.t)
                v_hat = v[name] / (1 - self.beta2**self.t)

                if name == "W":
                    param *= (
                        1 - self.learning_rate * self.weight_decay
                    )

                param -= (
                    self.learning_rate * m_hat
                    / (np.sqrt(v_hat) + self.epsilon)
                )
