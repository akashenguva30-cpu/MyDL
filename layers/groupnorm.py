
import numpy as np


class GroupNorm:
    def __init__(self, num_groups, epsilon=1e-5):
        if not isinstance(num_groups, int) or isinstance(num_groups, bool):
            raise ValueError("num_groups must be an integer")
        if num_groups <= 0:
            raise ValueError("num_groups must be positive")
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")

        self.num_groups = num_groups
        self.epsilon = epsilon

        self.gamma = None
        self.beta = None
        self.dgamma = None
        self.dbeta = None

        self.X_hat = None
        self.inv_std = None
        self.num_features = None

    def forward(self, X):
        if X.ndim != 2:
            raise ValueError("GroupNorm expects a 2D input")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("GroupNorm cannot process empty dimensions")

        batch_size, num_features = X.shape

        if num_features % self.num_groups != 0:
            raise ValueError(
                "num_features must be divisible by num_groups"
            )

        if self.gamma is None:
            self.gamma = np.ones(num_features)
            self.beta = np.zeros(num_features)
            self.num_features = num_features
        elif num_features != self.num_features:
            raise ValueError("Input feature count changed")

        features_per_group = num_features // self.num_groups

        grouped = X.reshape(
            batch_size, self.num_groups, features_per_group
        )

        mean = np.mean(grouped, axis=2, keepdims=True)
        variance = np.var(grouped, axis=2, keepdims=True)

        inv_std = 1.0 / np.sqrt(variance + self.epsilon)
        normalized = (grouped - mean) * inv_std

        self.X_hat = normalized.reshape(batch_size, num_features)
        self.inv_std = np.broadcast_to(
            inv_std, grouped.shape
        ).reshape(batch_size, num_features)

        return self.gamma * self.X_hat + self.beta

    def backward(self, grad_output):
        batch_size, num_features = grad_output.shape
        features_per_group = num_features // self.num_groups

        self.dgamma = np.sum(
            grad_output * self.X_hat, axis=0
        )
        self.dbeta = np.sum(grad_output, axis=0)

        q = grad_output * self.gamma

        q_grouped = q.reshape(
            batch_size, self.num_groups, features_per_group
        )
        xhat_grouped = self.X_hat.reshape(
            batch_size, self.num_groups, features_per_group
        )
        inv_grouped = self.inv_std.reshape(
            batch_size, self.num_groups, features_per_group
        )

        mean_q = np.mean(q_grouped, axis=2, keepdims=True)
        mean_q_xhat = np.mean(
            q_grouped * xhat_grouped, axis=2, keepdims=True
        )

        grad_grouped = inv_grouped * (
            q_grouped
            - mean_q
            - xhat_grouped * mean_q_xhat
        )

        return grad_grouped.reshape(batch_size, num_features)
