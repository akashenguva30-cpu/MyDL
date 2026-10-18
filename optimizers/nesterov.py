
class Nesterov:

    def __init__(self, learning_rate=0.01, beta=0.9):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        if not 0 <= beta < 1:
            raise ValueError("beta must be in [0, 1)")

        self.learning_rate = learning_rate
        self.beta = beta

        # Persistent velocity for each trainable layer
        self.velocities = {}

    def step(self, model, gradient_fn):

        # Initialize velocities if this is the first step
        for index, layer in enumerate(model.layers):
            if hasattr(layer, "W"):
                if index not in self.velocities:
                    self.velocities[index] = {
                        "W": layer.W * 0,
                        "b": layer.b * 0,
                    }

        # Save the current parameters
        original_params = {}

        for index, layer in enumerate(model.layers):
            if hasattr(layer, "W"):
                original_params[index] = {
                    "W": layer.W.copy(),
                    "b": layer.b.copy(),
                }

        try:
            # Move temporarily to the look-ahead position
            for index, layer in enumerate(model.layers):
                if hasattr(layer, "W"):
                    velocity = self.velocities[index]

                    layer.W -= (
                        self.learning_rate * self.beta * velocity["W"]
                    )
                    layer.b -= (
                        self.learning_rate * self.beta * velocity["b"]
                    )

            # Recalculate gradients at the look-ahead position
            gradient_fn()

        finally:
            # Restore the actual parameters, even if gradient_fn fails
            for index, layer in enumerate(model.layers):
                if hasattr(layer, "W"):
                    layer.W[...] = original_params[index]["W"]
                    layer.b[...] = original_params[index]["b"]

        # Update velocity using look-ahead gradients
        for index, layer in enumerate(model.layers):
            if hasattr(layer, "W"):
                velocity = self.velocities[index]

                velocity["W"] = (
                    self.beta * velocity["W"] + layer.dW
                )
                velocity["b"] = (
                    self.beta * velocity["b"] + layer.db
                )

                # Apply the actual parameter update
                layer.W -= self.learning_rate * velocity["W"]
                layer.b -= self.learning_rate * velocity["b"]
