
import numpy as np


class Dropout:
    def __init__(self, rate=0.5):
        if not 0 <= rate < 1:
            raise ValueError("Dropout rate must be in [0, 1).")

        self.rate = rate
        self.training = True
        self.mask = None

    def forward(self, X):
        if not self.training or self.rate == 0:
            self.mask = None
            return X

        keep_prob = 1 - self.rate

        self.mask = (
            np.random.random(X.shape) < keep_prob
        ) / keep_prob

        return X * self.mask

    def backward(self, grad_output):
        if self.mask is None:
            return grad_output

        return grad_output * self.mask
