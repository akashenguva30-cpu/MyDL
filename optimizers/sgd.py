class SGD:

    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate

    def step(self, model):

        for layer in model.layers:

            if hasattr(layer, "W"):

                layer.W -= self.learning_rate * layer.dW
                layer.b -= self.learning_rate * layer.db
                