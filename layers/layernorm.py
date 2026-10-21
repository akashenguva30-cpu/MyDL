
import numpy as np


class LayerNorm:
    def __init__(self, epsilon=1e-5):
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")

        self.epsilon = epsilon

        self.gamma = None
        self.beta = None
        self.dgamma = None
        self.dbeta = None

        self.X_hat = None
        self.inv_std = None

    def forward(self, X):
        if X.ndim != 2:
            raise ValueError("LayerNorm expects a 2D input")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("LayerNorm cannot process empty dimensions")

        if self.gamma is None:
            self.gamma = np.ones(X.shape[1])
            self.beta = np.zeros(X.shape[1])
        elif X.shape[1] != self.gamma.shape[0]:
            raise ValueError("Input feature count changed")

        mean = np.mean(X, axis=1, keepdims=True)
        variance = np.var(X, axis=1, keepdims=True)

        self.inv_std = 1.0 / np.sqrt(variance + self.epsilon)
        self.X_hat = (X - mean) * self.inv_std

        return self.gamma * self.X_hat + self.beta

    def backward(self, grad_output):
        batch_size, num_features = grad_output.shape

        self.dgamma = np.sum(
            grad_output * self.X_hat, axis=0
        )
        self.dbeta = np.sum(grad_output, axis=0)

        q = grad_output * self.gamma

        grad_input = (
            self.inv_std / num_features
        ) * (
            num_features * q
            - np.sum(q, axis=1, keepdims=True)
            - self.X_hat
            * np.sum(q * self.X_hat, axis=1, keepdims=True)
        )

        return grad_input
