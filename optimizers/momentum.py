
class Momentum:

    def __init__(self, learning_rate=0.01, beta=0.9):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        if not 0 <= beta < 1:
            raise ValueError("beta must be in [0, 1)")

        self.learning_rate = learning_rate
        self.beta = beta

        # Persistent velocity for each trainable layer
        self.velocities = {}

    def step(self, model):

        for index, layer in enumerate(model.layers):

            if hasattr(layer, "W"):

                if index not in self.velocities:
                    self.velocities[index] = {
                        "W": layer.W * 0,
                        "b": layer.b * 0,
                    }

                velocity = self.velocities[index]

                # Update velocity
                velocity["W"] = (
                    self.beta * velocity["W"] + layer.dW
                )

                velocity["b"] = (
                    self.beta * velocity["b"] + layer.db
                )

                # Update parameters
                layer.W -= self.learning_rate * velocity["W"]
                layer.b -= self.learning_rate * velocity["b"]
