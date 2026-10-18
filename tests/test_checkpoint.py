import numpy as np
import pytest

from model import Sequential
from layers.dense import Dense
from layers.activation import ReLU, Sigmoid
from training.checkpoint import ModelCheckpoint


def build_model():
    np.random.seed(42)

    return Sequential([
        Dense(2, 4),
        ReLU(),
        Dense(4, 1),
        Sigmoid(),
    ])


def test_save_and_restore_parameters(tmp_path):
    model = build_model()
    checkpoint = ModelCheckpoint(tmp_path / "best_model.npz")

    original_parameters = [
        (layer.W.copy(), layer.b.copy())
        for layer in model.layers
        if isinstance(layer, Dense)
    ]

    checkpoint.save(model, epoch=20, validation_loss=0.15)

    # Deliberately corrupt the model parameters.
    for layer in model.layers:
        if isinstance(layer, Dense):
            layer.W[:] = 999
            layer.b[:] = 999

    metadata = checkpoint.load(model)

    assert metadata["epoch"] == 20
    assert metadata["validation_loss"] == pytest.approx(0.15)

    restored_parameters = [
        (layer.W, layer.b)
        for layer in model.layers
        if isinstance(layer, Dense)
    ]

    for (expected_W, expected_b), (actual_W, actual_b) in zip(
        original_parameters, restored_parameters
    ):
        np.testing.assert_array_equal(actual_W, expected_W)
        np.testing.assert_array_equal(actual_b, expected_b)


def test_restored_model_produces_same_predictions(tmp_path):
    model = build_model()
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])

    expected_predictions = model.forward(X).copy()

    checkpoint = ModelCheckpoint(tmp_path / "best_model.npz")
    checkpoint.save(model, epoch=10, validation_loss=0.2)

    # Change parameters, then restore the saved model.
    for layer in model.layers:
        if isinstance(layer, Dense):
            layer.W += 10
            layer.b += 10

    checkpoint.load(model)
    actual_predictions = model.forward(X)

    np.testing.assert_allclose(
        actual_predictions,
        expected_predictions,
        rtol=1e-7,
        atol=1e-7,
    )


def test_missing_checkpoint_raises_error(tmp_path):
    model = build_model()
    checkpoint = ModelCheckpoint(tmp_path / "missing.npz")

    with pytest.raises(FileNotFoundError):
        checkpoint.load(model)


def test_mismatched_model_architecture_is_rejected(tmp_path):
    checkpoint = ModelCheckpoint(tmp_path / "best_model.npz")

    checkpoint.save(build_model(), epoch=5, validation_loss=0.3)

    incompatible_model = Sequential([
        Dense(2, 3),
        ReLU(),
        Dense(3, 1),
        Sigmoid(),
    ])

    with pytest.raises(ValueError, match="Weight shape mismatch"):
        checkpoint.load(incompatible_model)


def test_invalid_checkpoint_metadata_is_rejected(tmp_path):
    model = build_model()
    checkpoint = ModelCheckpoint(tmp_path / "best_model.npz")

    with pytest.raises(ValueError):
        checkpoint.save(model, epoch=-1, validation_loss=0.2)

    with pytest.raises(ValueError):
        checkpoint.save(model, epoch=1, validation_loss=float("nan"))