
from optimizers._parameters import trainable_parameters


class Nesterov:
    def __init__(self, learning_rate=0.01, beta=0.9):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0 <= beta < 1:
            raise ValueError("beta must be in [0, 1)")

        self.learning_rate = learning_rate
        self.beta = beta
        self.velocities = {}

    def step(self, model, gradient_fn):
        params_by_layer = {}

        for index, layer in enumerate(model.layers):
            params = trainable_parameters(layer)
            if not params:
                continue

            params_by_layer[index] = params

            if index not in self.velocities:
                self.velocities[index] = {
                    name: param * 0
                    for name, (param, _) in params.items()
                }

        original_params = {}
        original_running_stats = {}

        for index, layer in enumerate(model.layers):
            params = params_by_layer.get(index)
            if params is None:
                continue

            original_params[index] = {
                name: param.copy()
                for name, (param, _) in params.items()
            }

            if hasattr(layer, "running_mean"):
                original_running_stats[index] = (
                    layer.running_mean.copy(),
                    layer.running_var.copy(),
                )

        try:
            for index, params in params_by_layer.items():
                velocity = self.velocities[index]

                for name, (param, _) in params.items():
                    param -= (
                        self.learning_rate
                        * self.beta
                        * velocity[name]
                    )

            gradient_fn()

        finally:
            for index, params in params_by_layer.items():
                for name, (param, _) in params.items():
                    param[...] = original_params[index][name]

            for index, stats in original_running_stats.items():
                layer = model.layers[index]
                layer.running_mean[...] = stats[0]
                layer.running_var[...] = stats[1]

        
        for index in params_by_layer:
            # Refresh gradients: gradient_fn() calculated new ones
            # at the look-ahead position.
            params = trainable_parameters(model.layers[index])
            velocity = self.velocities[index]

            for name, (param, grad) in params.items():
                velocity[name] = self.beta * velocity[name] + grad
                param -= self.learning_rate * velocity[name]

