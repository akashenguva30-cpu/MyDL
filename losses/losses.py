import numpy as np


class MSELoss:

    def __init__(self):
        self.y_pred = None
        self.y_true = None

    def forward(self, y_pred, y_true):
        self.y_pred = y_pred
        self.y_true = y_true

        return np.mean((y_pred - y_true) ** 2)

    def backward(self):
        N = self.y_true.shape[0]

        return 2 * (self.y_pred - self.y_true) / N

class BCELoss:

    def __init__(self):
        self.y_pred = None
        self.y_true = None

    def forward(self, y_pred, y_true):

        self.y_pred = y_pred
        self.y_true = y_true

        eps = 1e-15

        y_pred = np.clip(
            y_pred,
            eps,
            1 - eps
        )

        return -np.mean(
            y_true * np.log(y_pred)
            + (1 - y_true) * np.log(1 - y_pred)
        )

    def backward(self):

        N = self.y_true.shape[0]

        eps = 1e-15

        y_pred = np.clip(
            self.y_pred,
            eps,
            1 - eps
        )

        return (
            -self.y_true / y_pred
            + (1 - self.y_true) / (1 - y_pred)
        ) / N