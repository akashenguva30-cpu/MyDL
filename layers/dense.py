import numpy as np

class Dense:

    def __init__(self, input_dim, output_dim):
        self.W = np.random.randn(input_dim, output_dim) * np.sqrt(2 / input_dim)
        self.b= np.zeros(output_dim)

        self.X= None
        self.dW= None
        self.db= None

    def forward(self,X):
        self.X= X

        return X@self.W + self.b

    def backward(self, grad_output):

        self.dW = self.X.T @ grad_output

        self.db = np.sum(grad_output, axis=0)

        grad_input = grad_output @ self.W.T

        return grad_input
