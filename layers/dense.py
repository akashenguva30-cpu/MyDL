
import numpy as np


class Dense:

    def __init__(self, input_dim, output_dim, init="he"):
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.init = init

        if init == "he":
            self.W = np.random.randn(input_dim, output_dim) * np.sqrt(2 / input_dim)

        elif init == "xavier_uniform":
            limit = np.sqrt(6 / (input_dim + output_dim))
            self.W = np.random.uniform(
                -limit, limit, size=(input_dim, output_dim)
            )

        else:
            raise ValueError(f"Unknown initialization: {init}")

        self.b = np.zeros(output_dim)

        self.X = None
        self.dW = None
        self.db = None

    def forward(self, X):
        self.X = X
        return X @ self.W + self.b

    def backward(self, grad_output):
        self.dW = self.X.T @ grad_output
        self.db = np.sum(grad_output, axis=0)
        grad_input = grad_output @ self.W.T
        return grad_input
