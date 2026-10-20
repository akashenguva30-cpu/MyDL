
class SGD:

    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate

    def step(self, model, regularization=None):

        for layer in model.layers:

            if hasattr(layer, "W"):

                dW = layer.dW

                if regularization is not None:
                    dW = dW + regularization.gradient(layer.W)

                layer.W -= self.learning_rate * dW
                layer.b -= self.learning_rate * layer.db
