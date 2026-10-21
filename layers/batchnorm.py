
import numpy as np


class BatchNorm:
    def __init__(self, momentum=0.9, epsilon=1e-5):
        if not 0 <= momentum < 1:
            raise ValueError("momentum must be in [0, 1)")

        if epsilon <= 0:
            raise ValueError("epsilon must be positive")

        self.momentum = momentum
        self.epsilon = epsilon
        self.training = True

        # Trainable parameters; initialized on the first forward pass.
        self.gamma = None
        self.beta = None
        self.dgamma = None
        self.dbeta = None

        # Statistics used during inference.
        self.running_mean = None
        self.running_var = None

        # Cached values used during backpropagation.
        self.X = None
        self.X_hat = None
        self.batch_mean = None
        self.batch_var = None
        self.inv_std = None

    def _initialize(self, num_features):
        self.gamma = np.ones(num_features)
        self.beta = np.zeros(num_features)

        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)

    def forward(self, X):
        if X.ndim != 2:
            raise ValueError("BatchNorm expects a 2D input")

        if X.shape[0] == 0:
            raise ValueError("BatchNorm cannot process an empty batch")

        if self.gamma is None:
            self._initialize(X.shape[1])
        elif X.shape[1] != self.gamma.shape[0]:
            raise ValueError("Input feature count changed")

        self.X = X

        if self.training:
            self.batch_mean = np.mean(X, axis=0)
            self.batch_var = np.var(X, axis=0)

            self.inv_std = 1.0 / np.sqrt(
                self.batch_var + self.epsilon
            )

            self.X_hat = (
                X - self.batch_mean
            ) * self.inv_std

            self.running_mean = (
                self.momentum * self.running_mean
                + (1 - self.momentum) * self.batch_mean
            )

            self.running_var = (
                self.momentum * self.running_var
                + (1 - self.momentum) * self.batch_var
            )

        else:
            self.inv_std = 1.0 / np.sqrt(
                self.running_var + self.epsilon
            )

            self.X_hat = (
                X - self.running_mean
            ) * self.inv_std

        return self.gamma * self.X_hat + self.beta

    def backward(self, grad_output):
        batch_size = grad_output.shape[0]

        self.dgamma = np.sum(
            grad_output * self.X_hat, axis=0
        )
        self.dbeta = np.sum(grad_output, axis=0)

        if self.training:
            sum_grad = np.sum(grad_output, axis=0)
            sum_grad_xhat = np.sum(
                grad_output * self.X_hat, axis=0
            )

            grad_input = (
                self.gamma
                * self.inv_std
                / batch_size
                * (
                    batch_size * grad_output
                    - sum_grad
                    - self.X_hat * sum_grad_xhat
                )
            )

        else:
            grad_input = (
                grad_output * self.gamma * self.inv_std
            )

        return grad_input
