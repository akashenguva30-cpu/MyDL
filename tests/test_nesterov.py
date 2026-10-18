import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest

from optimizers.nesterov import Nesterov


class DummyLayer:
    def __init__(self):
        self.W = np.array([2.0])
        self.b = np.array([1.0])
        self.dW = np.zeros(1)
        self.db = np.zeros(1)


class DummyModel:
    def __init__(self):
        self.layers = [DummyLayer()]


def test_first_step_matches_sgd():
    model = DummyModel()
    optimizer = Nesterov(learning_rate=0.1, beta=0.9)

    def gradient_fn():
        model.layers[0].dW = np.array([3.0])
        model.layers[0].db = np.array([2.0])

    optimizer.step(model, gradient_fn)

    np.testing.assert_allclose(model.layers[0].W, [1.7])
    np.testing.assert_allclose(model.layers[0].b, [0.8])


def test_gradient_is_calculated_at_lookahead():
    model = DummyModel()
    optimizer = Nesterov(learning_rate=0.1, beta=0.9)

    # First update establishes nonzero velocity.
    def first_gradient():
        model.layers[0].dW = np.array([1.0])
        model.layers[0].db = np.array([0.0])

    optimizer.step(model, first_gradient)

    # The next gradient callback must see look-ahead parameters.
    observed_weights = []

    def second_gradient():
        observed_weights.append(model.layers[0].W.copy())
        model.layers[0].dW = np.array([2.0])
        model.layers[0].db = np.array([0.0])

    optimizer.step(model, second_gradient)

    # Current W after first update is 1.9.
    # Look-ahead W = 1.9 - 0.1 * 0.9 * 1.0 = 1.81.
    np.testing.assert_allclose(observed_weights[0], [1.81])


def test_velocity_persists_between_steps():
    model = DummyModel()
    optimizer = Nesterov(learning_rate=0.1, beta=0.9)

    def gradient_fn():
        model.layers[0].dW = np.array([1.0])
        model.layers[0].db = np.array([0.0])

    optimizer.step(model, gradient_fn)
    optimizer.step(model, gradient_fn)

    # v1 = 1; v2 = 0.9 * 1 + 1 = 1.9
    np.testing.assert_allclose(
        optimizer.velocities[0]["W"], [1.9]
    )


def test_parameters_are_restored_if_gradient_fails():
    model = DummyModel()
    optimizer = Nesterov(learning_rate=0.1, beta=0.9)

    original_W = model.layers[0].W.copy()
    original_b = model.layers[0].b.copy()

    def failing_gradient():
        model.layers[0].W[:] = 999.0
        raise RuntimeError("Gradient calculation failed")

    with pytest.raises(RuntimeError):
        optimizer.step(model, failing_gradient)

    np.testing.assert_allclose(model.layers[0].W, original_W)
    np.testing.assert_allclose(model.layers[0].b, original_b)


@pytest.mark.parametrize(
    "learning_rate,beta",
    [
        (0, 0.9),
        (-0.1, 0.9),
        (0.1, -0.1),
        (0.1, 1.0),
    ],
)
def test_invalid_hyperparameters(learning_rate, beta):
    with pytest.raises(ValueError):
        Nesterov(
            learning_rate=learning_rate,
            beta=beta,
        )

