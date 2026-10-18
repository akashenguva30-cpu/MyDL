from pathlib import Path

import numpy as np


class ModelCheckpoint:
    def __init__(self, path):
        self.path = Path(path)

    @staticmethod
    def _parameterized_layers(model):
        return [
            (index, layer)
            for index, layer in enumerate(model.layers)
            if hasattr(layer, "W") and hasattr(layer, "b")
        ]

    def save(self, model, epoch, validation_loss):
        if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer.")
        if not np.isfinite(validation_loss):
            raise ValueError("validation_loss must be finite.")

        layers = self._parameterized_layers(model)

        if not layers:
            raise ValueError("Model has no parameterized layers.")

        data = {
            "epoch": np.array(epoch),
            "validation_loss": np.array(validation_loss),
            "layer_indices": np.array(
                [index for index, _ in layers], dtype=np.int64
            ),
        }

        for index, layer in layers:
            data[f"layer_{index}_W"] = layer.W.copy()
            data[f"layer_{index}_b"] = layer.b.copy()

        self.path.parent.mkdir(parents=True, exist_ok=True)

        with self.path.open("wb") as file:
            np.savez(file, **data)

    def load(self, model):
        if not self.path.exists():
            raise FileNotFoundError(self.path)

        layers = dict(self._parameterized_layers(model))

        with np.load(self.path, allow_pickle=False) as data:
            saved_indices = data["layer_indices"].tolist()

            if set(saved_indices) != set(layers):
                raise ValueError(
                    "Checkpoint parameterized layers do not match the model."
                )

            # Validate all parameter shapes before changing the model.
            for index in saved_indices:
                layer = layers[index]
                saved_W = data[f"layer_{index}_W"]
                saved_b = data[f"layer_{index}_b"]

                if saved_W.shape != layer.W.shape:
                    raise ValueError(
                        f"Weight shape mismatch in layer {index}."
                    )
                if saved_b.shape != layer.b.shape:
                    raise ValueError(
                        f"Bias shape mismatch in layer {index}."
                    )

            # Restore parameters only after all shapes are validated.
            for index in saved_indices:
                layers[index].W[...] = data[f"layer_{index}_W"]
                layers[index].b[...] = data[f"layer_{index}_b"]

            return {
                "epoch": int(data["epoch"]),
                "validation_loss": float(data["validation_loss"]),
            }