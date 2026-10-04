import numpy as np


class ReLU:

    def __init__(self):
        self.X = None

    def forward(self, X):
        self.X = X
        return np.maximum(0, X)

    def backward(self, grad_output):
        return grad_output * (self.X > 0)

class Sigmoid:

    def __init__(self):
        self.output = None

    def forward(self, X):
        self.output = 1 / (1 + np.exp(-X))
        return self.output

    def backward(self, grad_output):
        return grad_output * self.output * (1 - self.output)