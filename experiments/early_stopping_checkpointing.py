import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from model import Sequential
from layers.dense import Dense
from layers.activation import ReLU, Sigmoid
from losses.losses import BCELoss
from optimizers.adamw import AdamW
from training.early_stopping import EarlyStopping
from training.checkpoint import ModelCheckpoint


# Training data: XOR corners
X_train = np.array([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
])

y_train = np.array([
    [0.0],
    [1.0],
    [1.0],
    [0.0],
])


# Validation data: points inside each XOR quadrant
X_val = np.array([
    [0.1, 0.1],
    [0.1, 0.9],
    [0.9, 0.1],
    [0.9, 0.9],
])

y_val = np.array([
    [0.0],
    [1.0],
    [1.0],
    [0.0],
])


def build_model():
    np.random.seed(42)

    model = Sequential([
        Dense(2, 4),
        ReLU(),
        Dense(4, 1),
        Sigmoid(),
    ])

    model.layers[0].b[:] = 0.1

    return model


def evaluate(model, X, y, loss_fn):
    predictions = model.forward(X)
    return float(loss_fn.forward(predictions, y))


def main():
    model = build_model()
    loss_fn = BCELoss()

    optimizer = AdamW(
        learning_rate=0.01,
        beta1=0.9,
        beta2=0.99,
        epsilon=1e-8,
        weight_decay=0.01,
    )

    early_stopping = EarlyStopping(
        patience=200,
        min_delta=1e-6,
    )

    max_epochs = 5000

    with TemporaryDirectory() as temp_dir:
        checkpoint = ModelCheckpoint(
            Path(temp_dir) / "best_model.npz"
        )

        for epoch in range(max_epochs):
            # 1. Training forward pass
            train_predictions = model.forward(X_train)
            train_loss = loss_fn.forward(
                train_predictions, y_train
            )

            # 2. Backpropagation
            grad = loss_fn.backward()
            model.backward(grad)

            # 3. Update parameters
            optimizer.step(model)

            # 4. Evaluate after the update on validation data
            validation_loss = evaluate(
                model, X_val, y_val, loss_fn
            )

            # 5. Track validation performance
            should_stop = early_stopping.step(
                validation_loss, epoch
            )

            # 6. Save whenever a new best is found
            if early_stopping.is_best:
                checkpoint.save(
                    model,
                    epoch=epoch,
                    validation_loss=validation_loss,
                )

            # Periodic progress reporting
            if epoch == 0 or (epoch + 1) % 500 == 0:
                print(
                    f"Epoch {epoch + 1:4d} | "
                    f"Train loss: {train_loss:.6f} | "
                    f"Validation loss: {validation_loss:.6f} | "
                    f"Best epoch: "
                    f"{early_stopping.best_epoch + 1}"
                )

            # 7. Stop when patience is exhausted
            if should_stop:
                print(
                    f"\nEarly stopping triggered at "
                    f"epoch {epoch + 1}."
                )
                break
        else:
            print(f"\nReached maximum epochs: {max_epochs}.")

        print(
            f"Best epoch: {early_stopping.best_epoch + 1}"
        )
        print(
            f"Best validation loss: "
            f"{early_stopping.best_loss:.8f}"
        )

        # 8. Restore the best model before leaving the
        # temporary directory.
        metadata = checkpoint.load(model)

        print(
            f"Restored checkpoint from epoch "
            f"{metadata['epoch'] + 1}."
        )

        restored_val_loss = evaluate(
            model, X_val, y_val, loss_fn
        )

        print(
            f"Restored validation loss: "
            f"{restored_val_loss:.8f}"
        )

        predictions = model.forward(X_val)

        print("\nValidation predictions:")
        for inputs, prediction in zip(X_val, predictions):
            print(f"{inputs} -> {prediction[0]:.6f}")


if __name__ == "__main__":
    main()