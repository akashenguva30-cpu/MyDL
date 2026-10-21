
from optimizers._parameters import trainable_parameters


class SGD:
    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate

    def step(self, model, regularization=None):
        for layer in model.layers:
            params = trainable_parameters(layer)

            for name, (param, grad) in params.items():
                if grad is None:
                    continue

                if name == "W" and regularization is not None:
                    grad = grad + regularization.gradient(param)

                param -= self.learning_rate * grad
