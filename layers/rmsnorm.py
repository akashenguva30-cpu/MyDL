
import numpy as np


class RMSNorm:
    def __init__(self, epsilon=1e-8):
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")

        self.epsilon = epsilon
        self.gamma = None
        self.dgamma = None
        self.X = None
        self.inv_rms = None
        self.X_hat = None

    def forward(self, X):
        if X.ndim != 2:
            raise ValueError("RMSNorm expects a 2D input")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("RMSNorm cannot process empty dimensions")

        if self.gamma is None:
            self.gamma = np.ones(X.shape[1])
        elif X.shape[1] != self.gamma.shape[0]:
            raise ValueError("Input feature count changed")

        self.X = X
        mean_square = np.mean(X ** 2, axis=1, keepdims=True)
        self.inv_rms = 1.0 / np.sqrt(mean_square + self.epsilon)
        self.X_hat = X * self.inv_rms

        return self.gamma * self.X_hat

    def backward(self, grad_output):
        num_features = self.X.shape[1]

        self.dgamma = np.sum(
            grad_output * self.X_hat,
            axis=0,
        )

        grad_scaled = grad_output * self.gamma

        correction = np.mean(
            grad_scaled * self.X,
            axis=1,
            keepdims=True,
        )

        grad_input = (
            self.inv_rms * grad_scaled
            - (self.inv_rms ** 3) * self.X * correction
        )

        return grad_input
